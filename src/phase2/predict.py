from __future__ import annotations

import csv
import logging
from pathlib import Path

import cv2
import numpy as np

from .config import Phase2Config

LOGGER = logging.getLogger("phase2")


def run_predictions(config: Phase2Config, weights_path: Path) -> Path:
    from ultralytics import YOLO

    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    metadata_csv = config.phase1_dir / "reports" / "phase1_metadata.csv"
    if not metadata_csv.exists():
        raise FileNotFoundError(f"phase1_metadata.csv not found: {metadata_csv}")

    val_samples = _load_val_samples(metadata_csv)
    LOGGER.info("Running predictions on %d val samples", len(val_samples))

    predictions_dir = config.output_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights_path))

    for sample in val_samples:
        sample_id = sample["sample_id"]
        image_path = config.phase1_dir / sample["image_path"]

        if not image_path.exists():
            LOGGER.warning("Image not found for %s: %s — writing blank mask", sample_id, image_path)
            _write_blank_mask(predictions_dir / f"{sample_id}_pred_mask.png", config.imgsz)
            continue

        results = model.predict(str(image_path), imgsz=config.imgsz, verbose=False)
        result = results[0]

        pred_mask_path = predictions_dir / f"{sample_id}_pred_mask.png"
        mask = _rasterize_prediction(result, config.imgsz)
        ok = cv2.imwrite(str(pred_mask_path), mask)
        if not ok:
            raise RuntimeError(f"Failed to write predicted mask: {pred_mask_path}")

    LOGGER.info("Predictions saved to %s", predictions_dir)
    return predictions_dir


def _load_val_samples(metadata_csv: Path) -> list[dict[str, str]]:
    with metadata_csv.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return [row for row in reader if row.get("split") == "val"]


def _rasterize_prediction(result, imgsz: int) -> np.ndarray:
    mask = np.zeros((imgsz, imgsz), dtype=np.uint8)

    if result.masks is None or len(result.masks) == 0:
        return mask

    # Merge all predicted instance masks via union
    for seg_mask in result.masks.data:
        binary = (seg_mask.cpu().numpy() > 0.5).astype(np.uint8)
        # Resize to target imgsz if the model returned a different size
        if binary.shape != (imgsz, imgsz):
            binary = cv2.resize(binary, (imgsz, imgsz), interpolation=cv2.INTER_NEAREST)
        mask = np.maximum(mask, binary * 255)

    return mask


def _write_blank_mask(path: Path, imgsz: int) -> None:
    blank = np.zeros((imgsz, imgsz), dtype=np.uint8)
    cv2.imwrite(str(path), blank)
