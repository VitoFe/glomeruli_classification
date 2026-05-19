from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from .config import Phase2Config

LOGGER = logging.getLogger("phase2")


def run_evaluation(config: Phase2Config, weights_path: Path, pred_dir: Path) -> dict:
    from ultralytics import YOLO

    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    data_yaml = config.phase1_dir / "yolo_dataset" / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")

    model = YOLO(str(weights_path))
    LOGGER.info("Running model.val() on %s", data_yaml)
    metrics = model.val(data=str(data_yaml), imgsz=config.imgsz, device=config.device, verbose=False)

    map50_box = float(getattr(metrics.box, "map50", 0.0) or 0.0)
    map50_95_box = float(getattr(metrics.box, "map", 0.0) or 0.0)
    map50_mask = float(getattr(metrics.seg, "map50", 0.0) or 0.0)
    map50_95_mask = float(getattr(metrics.seg, "map", 0.0) or 0.0)

    metadata_csv = config.phase1_dir / "reports" / "phase1_metadata.csv"
    val_samples = _load_val_samples(metadata_csv)
    LOGGER.info("Computing pixel-wise Dice/IoU for %d val samples", len(val_samples))

    per_sample_rows: list[dict[str, object]] = []
    dice_scores: list[float] = []
    iou_scores: list[float] = []

    for sample in val_samples:
        sample_id = sample["sample_id"]
        slide_id = sample.get("slide_id", "")

        pred_mask_path = pred_dir / f"{sample_id}_pred_mask.png"
        pred_mask = _load_binary_mask(pred_mask_path, config.imgsz)

        gt_mask_rel = sample.get("mask_path", "")
        gt_mask_path = config.phase1_dir / gt_mask_rel if gt_mask_rel else None
        gt_mask = _load_binary_mask(gt_mask_path, config.imgsz) if gt_mask_path and gt_mask_path.exists() else np.zeros((config.imgsz, config.imgsz), dtype=np.uint8)

        if gt_mask_path and not gt_mask_path.exists():
            LOGGER.warning("Ground-truth mask not found for %s: %s", sample_id, gt_mask_path)

        dice = _dice(pred_mask, gt_mask)
        iou = _iou(pred_mask, gt_mask)
        dice_scores.append(dice)
        iou_scores.append(iou)

        per_sample_rows.append(
            {
                "sample_id": sample_id,
                "slide_id": slide_id,
                "split": "val",
                "dice": round(dice, 6),
                "iou": round(iou, 6),
                "pred_mask_path": str(pred_mask_path),
            }
        )

    reports_dir = config.output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    metadata_out = reports_dir / "phase2_metadata.csv"
    _write_csv(per_sample_rows, metadata_out)
    LOGGER.info("Wrote per-sample metrics to %s", metadata_out)

    summary = {
        "map50_box": map50_box,
        "map50_95_box": map50_95_box,
        "map50_mask": map50_mask,
        "map50_95_mask": map50_95_mask,
        "mean_dice": float(np.mean(dice_scores)) if dice_scores else 0.0,
        "mean_iou": float(np.mean(iou_scores)) if iou_scores else 0.0,
        "std_dice": float(np.std(dice_scores)) if dice_scores else 0.0,
        "std_iou": float(np.std(iou_scores)) if iou_scores else 0.0,
        "num_val_samples": len(val_samples),
        "model_size": config.model_size,
        "epochs": config.epochs,
        "best_weights": str(weights_path),
    }

    summary_out = reports_dir / "phase2_summary.json"
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info("Wrote summary to %s", summary_out)

    return summary


def _load_val_samples(metadata_csv: Path) -> list[dict[str, str]]:
    with metadata_csv.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return [row for row in reader if row.get("split") == "val"]


def _load_binary_mask(path: Path | None, imgsz: int) -> np.ndarray:
    if path is None or not path.exists():
        return np.zeros((imgsz, imgsz), dtype=np.uint8)
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return np.zeros((imgsz, imgsz), dtype=np.uint8)
    if img.shape != (imgsz, imgsz):
        img = cv2.resize(img, (imgsz, imgsz), interpolation=cv2.INTER_NEAREST)
    return (img > 127).astype(np.uint8)


def _dice(pred: np.ndarray, gt: np.ndarray) -> float:
    intersection = int((pred & gt).sum())
    total = int(pred.sum()) + int(gt.sum())
    if total == 0:
        return 1.0
    return 2 * intersection / total


def _iou(pred: np.ndarray, gt: np.ndarray) -> float:
    intersection = int((pred & gt).sum())
    union = int((pred | gt).sum())
    if union == 0:
        return 1.0
    return intersection / union


def _write_csv(rows: list[dict[str, object]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
