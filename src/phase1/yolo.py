"""YOLOv8-seg dataset formatting helpers."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np


def split_slide_ids(
    slide_ids: list[str],
    train_split: float,
    random_seed: int,
) -> tuple[set[str], set[str]]:
    """Split by slide to avoid leakage between train and validation."""
    unique_ids = sorted(set(slide_ids))
    if not unique_ids:
        return set(), set()

    shuffled = unique_ids[:]
    rng = random.Random(random_seed)
    rng.shuffle(shuffled)

    if len(shuffled) == 1:
        return {shuffled[0]}, set()

    train_count = int(round(len(shuffled) * train_split))
    train_count = max(1, min(len(shuffled) - 1, train_count))

    train_ids = set(shuffled[:train_count])
    val_ids = set(shuffled[train_count:])
    return train_ids, val_ids


def write_yolo_polygon_label(
    label_path: Path,
    class_id: int,
    polygon_norm: np.ndarray,
) -> None:
    if polygon_norm.ndim != 2 or polygon_norm.shape[1] != 2:
        raise ValueError("polygon_norm must have shape [N, 2]")

    if polygon_norm.shape[0] < 3:
        raise ValueError("polygon_norm must contain at least 3 vertices")

    coords = []
    for x_val, y_val in polygon_norm:
        coords.append(f"{float(x_val):.6f}")
        coords.append(f"{float(y_val):.6f}")

    line = f"{class_id} " + " ".join(coords) + "\n"
    label_path.write_text(line, encoding="utf-8")


def write_data_yaml(dataset_root: Path, class_name: str) -> Path:
    yaml_path = dataset_root / "data.yaml"
    content = (
        f"path: {dataset_root.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        f"  0: {class_name}\n"
    )
    yaml_path.write_text(content, encoding="utf-8")
    return yaml_path
