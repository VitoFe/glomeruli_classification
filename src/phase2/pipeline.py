from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from .config import Phase2Config
from .evaluate import run_evaluation
from .predict import run_predictions
from .train import run_training

LOGGER = logging.getLogger("phase2")


def run_phase2(config: Phase2Config) -> dict:
    config.validate()
    _prepare_output_dirs(config)

    LOGGER.info("Phase 2 — training")
    best_pt, _run_dir = run_training(config)

    LOGGER.info("Phase 2 — predictions")
    pred_dir = run_predictions(config, best_pt)

    LOGGER.info("Phase 2 — evaluation")
    summary = run_evaluation(config, best_pt, pred_dir)

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 2: YOLOv8-seg training and evaluation")
    parser.add_argument(
        "--phase1-dir",
        required=True,
        help="Root of Phase 1 artifacts (contains yolo_dataset/ and reports/)",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/phase2",
        help="Output directory for Phase 2 results",
    )
    parser.add_argument(
        "--model-size",
        default="m",
        choices=["n", "s", "m", "l", "x"],
        help="YOLOv8 model size variant",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Training batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument(
        "--device",
        default="0",
        help="Device to use for training/inference (e.g. '0', 'cpu')",
    )
    parser.add_argument(
        "--disable-mosaic",
        action="store_true",
        help="Disable mosaic augmentation (recommended for histopathology)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Train for 1 epoch only (smoke test)",
    )
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = build_arg_parser()
    args = parser.parse_args()
    config = Phase2Config.from_namespace(args)

    try:
        summary = run_phase2(config)
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        LOGGER.error("Phase 2 failed: %s", exc)
        raise SystemExit(1) from exc

    LOGGER.info("Phase 2 completed successfully")
    LOGGER.info("Summary: %s", json.dumps(summary, indent=2))


def _prepare_output_dirs(config: Phase2Config) -> None:
    for subdir in ("weights", "predictions", "reports", "yolo_run"):
        (config.output_dir / subdir).mkdir(parents=True, exist_ok=True)
