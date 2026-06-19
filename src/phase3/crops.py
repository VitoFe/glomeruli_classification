from __future__ import annotations

import csv
import logging
from pathlib import Path

import cv2
import numpy as np

from .config import Phase3Config

LOGGER = logging.getLogger("phase3")


def build_crops(config: Phase3Config) -> list[dict[str, str]]:
    """Load Phase 1 patches + GT masks, apply masks, tight-crop, resize, save.

    Returns the list of rows that will form crops_index.csv. Each row maps
    sample_id -> relative crop path (relative to config.output_dir).
    """
    metadata_csv = config.phase1_dir / "reports" / "phase1_metadata.csv"
    if not metadata_csv.exists():
        raise FileNotFoundError(f"phase1_metadata.csv not found: {metadata_csv}")

    samples = _load_all_samples(metadata_csv)
    LOGGER.info("Building crops for %d samples", len(samples))

    crops_dir = config.output_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    skipped = 0

    for sample in samples:
        sample_id = sample["sample_id"]

        image_path = config.phase1_dir / _to_path(sample["image_path"])
        mask_rel = sample.get("mask_path", "")
        mask_path = config.phase1_dir / _to_path(mask_rel) if mask_rel else None

        crop = _make_masked_crop(
            image_path, mask_path, config.crop_size, config.crop_padding_ratio
        )
        if crop is None:
            LOGGER.warning("Skipping %s: could not build crop", sample_id)
            skipped += 1
            continue

        crop_path = crops_dir / f"{sample_id}.png"
        ok = cv2.imwrite(str(crop_path), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError(f"Failed to write crop: {crop_path}")

        rows.append(
            {
                "sample_id": sample_id,
                "slide_id": sample.get("slide_id", ""),
                "split": sample.get("split", ""),
                # Always write with forward slashes so the CSV is portable across OS
                "crop_path": crop_path.relative_to(config.output_dir).as_posix(),
            }
        )

    LOGGER.info("Saved %d crops (%d skipped) to %s", len(rows), skipped, crops_dir)

    index_path = config.output_dir / "crops_index.csv"
    _write_csv(rows, index_path)
    LOGGER.info("Wrote crops_index.csv to %s", index_path)

    return rows


def _make_masked_crop(
    image_path: Path,
    mask_path: Path | None,
    crop_size: int,
    padding_ratio: float,
) -> np.ndarray | None:
    """Return an RGB (crop_size x crop_size) numpy array, or None on failure."""
    image = cv2.imread(str(image_path))
    if image is None:
        return None
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    h_img, w_img = image.shape[:2]
    mask = _load_binary_mask(mask_path, h_img)

    if mask.sum() == 0:
        # No valid mask — treat whole image as the region of interest
        mask = np.ones((h_img, w_img), dtype=np.uint8)

    # Zero-out background
    masked = image.copy()
    masked[mask == 0] = 0

    # Tight bounding box of the foreground mask
    ys, xs = np.where(mask > 0)
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())

    box_h = y_max - y_min
    box_w = x_max - x_min
    pad = int(max(box_h, box_w) * padding_ratio)

    y1 = max(0, y_min - pad)
    y2 = min(h_img, y_max + pad + 1)
    x1 = max(0, x_min - pad)
    x2 = min(w_img, x_max + pad + 1)

    crop = masked[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    crop = cv2.resize(crop, (crop_size, crop_size), interpolation=cv2.INTER_AREA)
    return crop


def _load_binary_mask(path: Path | None, imgsz: int) -> np.ndarray:
    if path is None or not path.exists():
        return np.zeros((imgsz, imgsz), dtype=np.uint8)
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return np.zeros((imgsz, imgsz), dtype=np.uint8)
    if img.ndim == 3:
        img = img.squeeze(-1)
    if img.shape != (imgsz, imgsz):
        img = cv2.resize(img, (imgsz, imgsz), interpolation=cv2.INTER_NEAREST)
    return (img > 127).astype(np.uint8)


def _to_path(p: str) -> Path:
    """Convert a CSV path string to a Path, normalising Windows backslashes."""
    return Path(p.replace("\\", "/"))


def _load_all_samples(metadata_csv: Path) -> list[dict[str, str]]:
    with metadata_csv.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader)


def _write_csv(rows: list[dict[str, str]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
