from __future__ import annotations

import logging
import shutil
from pathlib import Path

from .config import Phase2Config

LOGGER = logging.getLogger("phase2")


def run_training(config: Phase2Config) -> tuple[Path, Path]:
    from ultralytics import YOLO

    data_yaml = config.phase1_dir / "yolo_dataset" / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"YOLO data.yaml not found: {data_yaml}")

    model = YOLO(f"yolov8{config.model_size}-seg.pt")

    epochs = 1 if config.dry_run else config.epochs
    if config.dry_run:
        LOGGER.info("Dry-run mode: overriding epochs to 1")

    train_kwargs: dict[str, object] = {
        "data": str(data_yaml),
        "epochs": epochs,
        "batch": config.batch,
        "imgsz": config.imgsz,
        "device": config.device,
        "project": str(config.output_dir / "yolo_run"),
        "name": "train",
        "exist_ok": True,
    }
    if config.disable_mosaic:
        train_kwargs["mosaic"] = 0.0

    LOGGER.info("Starting YOLOv8%s-seg training for %d epoch(s)", config.model_size, epochs)
    model.train(**train_kwargs)

    run_dir = config.output_dir / "yolo_run" / "train"
    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"

    weights_dir = config.output_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    if best_pt.exists():
        shutil.copy2(best_pt, weights_dir / "best.pt")
        LOGGER.info("Copied best.pt to %s", weights_dir)
    else:
        LOGGER.warning("best.pt not found at %s", best_pt)

    if last_pt.exists():
        shutil.copy2(last_pt, weights_dir / "last.pt")
        LOGGER.info("Copied last.pt to %s", weights_dir)

    return best_pt, run_dir
