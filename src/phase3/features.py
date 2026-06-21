from __future__ import annotations

import csv
import logging
import math
from pathlib import Path

import cv2
import numpy as np

from .config import Phase3Config

LOGGER = logging.getLogger("phase3")


def _seed_everything(seed: int) -> None:
    """Make embedding extraction bit-reproducible across reruns.

    GPU floating-point kernels (cuDNN/cuBLAS attention & conv) are not
    bit-exact across runs by default even with a fixed random_state — this is
    the actual source of the run-to-run cluster-count drift observed in
    HDBSCAN/UMAP downstream (those libraries are themselves deterministic on
    identical input — verified separately). Forcing deterministic algorithms
    here, upstream of everything else, is what actually fixes it.
    """
    import os
    import random

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # cuDNN convolution/attention kernels pick the fastest algorithm by
        # default, which is not guaranteed bit-reproducible run to run.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Some PyTorch ops have no deterministic GPU implementation; setting
        # warn_only avoids hard-crashing the whole pipeline on one of those.
        torch.use_deterministic_algorithms(True, warn_only=True)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    except Exception as exc:  # pragma: no cover - torch always present here
        LOGGER.warning("Could not fully configure deterministic mode: %s", exc)

# Models that must be loaded via timm.create_model("hf-hub:...") rather than
# transformers.AutoModel — their HF repos ship a config that is NOT compatible
# with transformers' TimmWrapperModel shim (e.g. custom mlp_layer/act_layer),
# and AutoModel.from_pretrained raises:
#   TypeError: _create_timm_model_with_error_handling() got multiple values
#   for keyword argument 'num_classes'
# Each entry gives the extra kwargs timm needs, per the model's own README.
_TIMM_NATIVE_MODELS: dict[str, dict] = {
    "bioptimus/H0-mini": {"mlp_layer": "SwiGLUPacked", "act_layer": "SiLU"},
    "bioptimus/H-optimus-0": {"init_values": 1e-5, "dynamic_img_size": False},
    "bioptimus/H-optimus-1": {"init_values": 1e-5, "dynamic_img_size": False},
}


def _is_timm_native(model_name: str) -> bool:
    return model_name in _TIMM_NATIVE_MODELS


def _load_transformers_model(model_name: str, device):
    """Load a standard HF transformers ViT (DINOv2, DINOv3, UNI, ...).

    Returns (forward_fn, preprocess_fn) where:
      preprocess_fn(list[np.ndarray RGB]) -> opaque batch object
      forward_fn(batch object)            -> (B, T, D) numpy array (CLS + patches)
    """
    import torch
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    model.to(device)

    def preprocess_fn(batch_images: list[np.ndarray]):
        return processor(images=batch_images, return_tensors="pt").to(device)

    def forward_fn(inputs) -> np.ndarray:
        outputs = model(**inputs)
        return outputs.last_hidden_state.cpu().numpy()

    return forward_fn, preprocess_fn


def _load_timm_native(model_name: str, device):
    """Load a timm-hub-only checkpoint (H0-mini, H-optimus-0/1, ...).

    These ship HF configs that are incompatible with transformers' TimmWrapperModel
    shim, so they must go through timm.create_model("hf-hub:...") directly, per the
    model's own README. forward_features() on a timm ViT returns (B, T, D) with the
    CLS token at index 0 — the same convention _pool_features already expects.
    """
    import torch
    import timm
    from timm.data import resolve_data_config
    from timm.data.transforms_factory import create_transform

    extra_kwargs = dict(_TIMM_NATIVE_MODELS[model_name])
    # mlp_layer / act_layer are documented as class references (e.g.
    # timm.layers.SwiGLUPacked, torch.nn.SiLU); resolve the string names used in
    # the registry above to the actual classes timm.create_model expects.
    if "mlp_layer" in extra_kwargs:
        extra_kwargs["mlp_layer"] = getattr(timm.layers, extra_kwargs["mlp_layer"])
    if "act_layer" in extra_kwargs:
        extra_kwargs["act_layer"] = getattr(torch.nn, extra_kwargs["act_layer"])

    model = timm.create_model(f"hf-hub:{model_name}", pretrained=True, **extra_kwargs)
    model.eval()
    model.to(device)

    transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))

    def preprocess_fn(batch_images: list[np.ndarray]) -> "torch.Tensor":
        from PIL import Image

        tensors = [transform(Image.fromarray(img)) for img in batch_images]
        return torch.stack(tensors, dim=0).to(device)

    def forward_fn(batch_tensor) -> np.ndarray:
        # forward_features on a timm VisionTransformer returns (B, T, D):
        # token 0 is CLS, tokens 1: are spatial patches — same layout as
        # transformers' last_hidden_state, so _pool_features needs no changes.
        tokens = model.forward_features(batch_tensor)
        return tokens.cpu().numpy()

    return forward_fn, preprocess_fn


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

    _seed_everything(config.random_state)

    device = _resolve_device(config.device)
    LOGGER.info("Loading %s on %s (feature_mode=%s)", config.model_name, device, config.feature_mode)

    if _is_timm_native(config.model_name):
        forward_fn, preprocess_fn = _load_timm_native(config.model_name, device)
    else:
        forward_fn, preprocess_fn = _load_transformers_model(config.model_name, device)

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
        with torch.no_grad():
            hidden = forward_fn(preprocess_fn(batch_images))  # (B, T, D) numpy, CLS + patches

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