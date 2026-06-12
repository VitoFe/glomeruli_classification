from __future__ import annotations

import csv
import logging
from pathlib import Path

import cv2
import numpy as np

from .config import Phase3Config

LOGGER = logging.getLogger("phase3")


def extract_features(
    config: Phase3Config,
    crops_index: list[dict[str, str]],
) -> tuple[np.ndarray, list[str]]:
    """Extract DINOv2 CLS embeddings for every crop.

    Returns:
        embeddings: float32 array of shape (N, 768), L2-normalised.
        sample_ids: list of sample_id strings in row-matching order.
    """
    import torch
    from transformers import AutoImageProcessor, AutoModel

    device = _resolve_device(config.device)
    LOGGER.info("Loading %s on %s", config.model_name, device)

    processor = AutoImageProcessor.from_pretrained(config.model_name)
    model = AutoModel.from_pretrained(config.model_name)
    model.eval()
    model.to(device)

    features_dir = config.output_dir / "features"
    features_dir.mkdir(parents=True, exist_ok=True)

    sample_ids: list[str] = []
    embeddings_list: list[np.ndarray] = []

    batch_images: list[np.ndarray] = []
    batch_ids: list[str] = []

    def _flush() -> None:
        if not batch_images:
            return
        inputs = processor(images=batch_images, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        cls = outputs.last_hidden_state[:, 0, :].cpu().numpy()  # (B, 768)
        norms = np.linalg.norm(cls, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        embeddings_list.append(cls / norms)
        sample_ids.extend(batch_ids)
        batch_images.clear()
        batch_ids.clear()

    LOGGER.info("Extracting features for %d crops", len(crops_index))
    for row in crops_index:
        crop_rel = row["crop_path"]
        crop_path = config.output_dir / crop_rel
        img = cv2.imread(str(crop_path))
        if img is None:
            LOGGER.warning("Crop not found, skipping: %s", crop_path)
            continue
        batch_images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        batch_ids.append(row["sample_id"])
        if len(batch_images) >= config.batch_size:
            _flush()

    _flush()

    if not embeddings_list:
        raise RuntimeError("No embeddings extracted — check that crop images exist")

    embeddings = np.vstack(embeddings_list).astype(np.float32)
    LOGGER.info("Embeddings shape: %s", embeddings.shape)

    emb_path = features_dir / "embeddings.npy"
    np.save(str(emb_path), embeddings)
    LOGGER.info("Saved embeddings to %s", emb_path)

    index_path = features_dir / "feature_index.csv"
    _write_csv([{"sample_id": sid} for sid in sample_ids], index_path)
    LOGGER.info("Saved feature_index.csv to %s", index_path)

    return embeddings, sample_ids


def load_embeddings(config: Phase3Config) -> tuple[np.ndarray, list[str]]:
    """Load previously saved embeddings and feature index from disk."""
    features_dir = config.output_dir / "features"
    emb_path = features_dir / "embeddings.npy"
    index_path = features_dir / "feature_index.csv"

    if not emb_path.exists():
        raise FileNotFoundError(f"Embeddings not found: {emb_path}")
    if not index_path.exists():
        raise FileNotFoundError(f"Feature index not found: {index_path}")

    embeddings = np.load(str(emb_path))
    with index_path.open(encoding="utf-8", newline="") as fh:
        sample_ids = [row["sample_id"] for row in csv.DictReader(fh)]

    return embeddings, sample_ids


def _resolve_device(device: str):
    import torch

    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _write_csv(rows: list[dict[str, str]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
