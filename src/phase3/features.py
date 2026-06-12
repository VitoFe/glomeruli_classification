from __future__ import annotations

import csv
import logging
import math
from pathlib import Path

import cv2
import numpy as np

from .config import Phase3Config

LOGGER = logging.getLogger("phase3")


def extract_features(
    config: Phase3Config,
    crops_index: list[dict[str, str]],
) -> tuple[np.ndarray, list[str]]:
    """Extract DINOv2 embeddings for every crop.

    The embedding strategy is controlled by config.feature_mode:
      "cls"     — CLS token only (row 0 of last_hidden_state)
      "patches" — mean of spatial patch tokens (rows 1:)
      "both"    — L2-normalised concat of CLS + mean patches

    Returns:
        embeddings: float32 array of shape (N, D), L2-normalised.
        sample_ids: list of sample_id strings in row-matching order.
    """
    import torch
    from transformers import AutoImageProcessor, AutoModel

    device = _resolve_device(config.device)
    LOGGER.info("Loading %s on %s (feature_mode=%s)", config.model_name, device, config.feature_mode)

    processor = AutoImageProcessor.from_pretrained(config.model_name)
    model = AutoModel.from_pretrained(config.model_name)
    model.eval()
    model.to(device)

    features_dir = config.output_dir / "features"
    features_dir.mkdir(parents=True, exist_ok=True)

    sample_ids: list[str] = []
    slide_ids: list[str] = []
    embeddings_list: list[np.ndarray] = []

    batch_images: list[np.ndarray] = []
    batch_ids: list[str] = []
    batch_slides: list[str] = []

    def _flush() -> None:
        if not batch_images:
            return
        inputs = processor(images=batch_images, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)

        hidden = outputs.last_hidden_state.cpu().numpy()  # (B, T, D)
        vec = _pool_features(
            hidden, batch_images, config.feature_mode, config.mask_aware_pool
        )  # (B, D')

        norms = np.linalg.norm(vec, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        embeddings_list.append((vec / norms).astype(np.float32))
        sample_ids.extend(batch_ids)
        slide_ids.extend(batch_slides)
        batch_images.clear()
        batch_ids.clear()
        batch_slides.clear()

    LOGGER.info("Extracting features for %d crops", len(crops_index))
    for row in crops_index:
        crop_path = config.output_dir / row["crop_path"].replace("\\", "/")
        img = cv2.imread(str(crop_path))
        if img is None:
            LOGGER.warning("Crop not found, skipping: %s", crop_path)
            continue
        batch_images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        batch_ids.append(row["sample_id"])
        batch_slides.append(row.get("slide_id", ""))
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
    _write_csv(
        [{"sample_id": sid, "slide_id": slid} for sid, slid in zip(sample_ids, slide_ids)],
        index_path,
    )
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


def _pool_features(
    hidden: np.ndarray,
    images: list[np.ndarray],
    mode: str,
    mask_aware: bool,
) -> np.ndarray:
    """Pool DINOv2 hidden states according to mode.

    hidden: (B, T, D) — T = 1 CLS + N_patches
    images: list of B RGB uint8 crops (background is exactly 0); used to
            down-weight background patches when mask_aware is True.
    """
    cls = hidden[:, 0, :]           # (B, D)
    patches = hidden[:, 1:, :]      # (B, N_patches, D)

    if mode == "cls":
        return cls

    if mask_aware:
        mean_patches = _masked_patch_mean(patches, images)
    else:
        mean_patches = patches.mean(axis=1)  # (B, D)

    if mode == "patches":
        return mean_patches
    # "both": concatenate and let PCA reduce later
    return np.concatenate([cls, mean_patches], axis=1)  # (B, 2D)


def _masked_patch_mean(patches: np.ndarray, images: list[np.ndarray]) -> np.ndarray:
    """Foreground-weighted mean of patch tokens.

    For each image, the non-black mask is down-sampled to the DINOv2 patch grid
    and used as per-patch weights, so zeroed background patches do not dilute the
    pooled embedding. Falls back to a plain mean for fully-black crops or when the
    patch count is not a perfect square (cannot infer the grid).
    """
    n_batch, n_patches, dim = patches.shape
    grid = int(round(math.sqrt(n_patches)))
    if grid * grid != n_patches:
        return patches.mean(axis=1)

    out = np.empty((n_batch, dim), dtype=patches.dtype)
    for i in range(n_batch):
        img = images[i]
        fg = (img.max(axis=2) > 0).astype(np.float32)  # (H, W)
        weights = cv2.resize(fg, (grid, grid), interpolation=cv2.INTER_AREA).reshape(-1)
        total = float(weights.sum())
        if total < 1e-6:
            out[i] = patches[i].mean(axis=0)
        else:
            weights = weights / total
            out[i] = (patches[i] * weights[:, None]).sum(axis=0)
    return out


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
