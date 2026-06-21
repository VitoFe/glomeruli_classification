from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from .cluster import preprocess_embeddings, run_clustering
from .config import Phase3Config
from .crops import build_crops
from .features import extract_features
from .reduce import run_reduction, run_umap
from .visualize import run_visualization

LOGGER = logging.getLogger("phase3")


def run_phase3(config: Phase3Config) -> dict:
    config.validate()
    _prepare_output_dirs(config)

    LOGGER.info("Phase 3 — building masked glomerulus crops")
    crops_index = build_crops(config)

    if config.dry_run:
        LOGGER.info("Dry run: limiting to 16 samples")
        crops_index = crops_index[:16]

    LOGGER.info("Phase 3 — extracting DINOv2 features (%d crops)", len(crops_index))
    embeddings, sample_ids = extract_features(config, crops_index)

    LOGGER.info("Phase 3 — pre-processing embeddings (batch correction + PCA)")
    proc_embeddings = preprocess_embeddings(config, embeddings, sample_ids, crops_index)

    # Compute UMAP → N-D for HDBSCAN (avoids concentration-of-measure in PCA space)
    hdbscan_coords: np.ndarray | None = None
    if config.hdbscan_umap_components > 0 and config.cluster_method in ("hdbscan", "both"):
        LOGGER.info(
            "Phase 3 — UMAP %d-D projection for HDBSCAN", config.hdbscan_umap_components
        )
        hdbscan_coords = run_umap(
            proc_embeddings, config.random_state, config.hdbscan_umap_components
        )
        if hdbscan_coords is None:
            LOGGER.warning("UMAP for HDBSCAN failed — falling back to PCA embeddings")

    LOGGER.info("Phase 3 — clustering")
    cluster_results = run_clustering(
        config, proc_embeddings, sample_ids, crops_index, hdbscan_coords=hdbscan_coords
    )

    LOGGER.info("Phase 3 — dimensionality reduction (2D visualization)")
    run_reduction(config, proc_embeddings, sample_ids)

    LOGGER.info("Phase 3 — visualization")
    run_visualization(config)

    summary = {
        "n_samples": len(sample_ids),
        "n_clusters": config.n_clusters,
        "cluster_method": config.cluster_method,
        "reducer": config.reducer,
        "model_name": config.model_name,
        "embedding_dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else -1,
        "clustering_dim": int(proc_embeddings.shape[1]) if proc_embeddings.ndim == 2 else -1,
        "cluster_results": cluster_results,
        "config": {
            "phase1_dir": str(config.phase1_dir),
            "output_dir": str(config.output_dir),
            "crop_size": config.crop_size,
            "crop_padding_ratio": config.crop_padding_ratio,
            "mask_mode": config.mask_mode,
            "random_state": config.random_state,
            "batch_size": config.batch_size,
            "device": config.device,
            "feature_mode": config.feature_mode,
            "mask_aware_pool": config.mask_aware_pool,
            "pca_components": config.pca_components,
            "pca_whiten": config.pca_whiten,
            "batch_correct": config.batch_correct,
            "hdbscan_umap_components": config.hdbscan_umap_components,
        },
    }

    reports_dir = config.output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_path = reports_dir / "phase3_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info("Wrote phase3_summary.json to %s", summary_path)

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 3: Unsupervised necrotization profiling via DINOv2 + clustering"
    )
    parser.add_argument(
        "--phase1-dir",
        required=True,
        help="Root of Phase 1 artifacts (contains reports/ and masks/)",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/phase3",
        help="Output directory for Phase 3 results",
    )
    parser.add_argument(
        "--model-name",
        default="facebook/dinov2-base",
        help="HuggingFace DINOv2 model identifier",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Compute device: 'auto', 'cpu', '0', 'cuda:0'",
    )
    parser.add_argument(
        "--crop-size",
        type=int,
        default=224,
        help="Target size (pixels) for masked glomerulus crops",
    )
    parser.add_argument(
        "--crop-padding-ratio",
        type=float,
        default=0.1,
        help="Fractional padding added around the mask bounding box",
    )
    parser.add_argument(
        "--mask-mode",
        default="hard",
        choices=["hard", "soft", "none"],
        help=(
            "Background treatment for crops: 'hard' (zero to black, legacy), "
            "'soft' (feathered attenuation), 'none' (keep surrounding tissue). "
            "'hard' is out-of-distribution for DINOv2 — try all three."
        ),
    )
    parser.add_argument(
        "--n-clusters",
        type=int,
        default=6,
        help="Number of KMeans clusters (target: 6 necrotization stages)",
    )
    parser.add_argument(
        "--cluster-method",
        default="both",
        choices=["kmeans", "hdbscan", "both"],
        help="Clustering algorithm(s) to apply",
    )
    parser.add_argument(
        "--reducer",
        default="both",
        choices=["umap", "tsne", "both"],
        help="Dimensionality reduction method(s) for visualization",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for DINOv2 feature extraction",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Process only 16 samples (smoke test)",
    )
    parser.add_argument(
        "--feature-mode",
        default="patches",
        choices=["cls", "patches", "both"],
        help=(
            "DINOv2 pooling strategy: 'cls' (CLS token), "
            "'patches' (mean of spatial tokens), "
            "'both' (CLS + mean patches concatenated)"
        ),
    )
    parser.add_argument(
        "--no-mask-aware-pool",
        dest="mask_aware_pool",
        action="store_false",
        help=(
            "Disable foreground-weighted patch pooling. By default, background "
            "(black) patches are down-weighted so they do not dilute embeddings."
        ),
    )
    parser.add_argument(
        "--pca-components",
        type=int,
        default=64,
        help=(
            "Reduce embeddings to this many PCA components before clustering "
            "(0 = disabled). Improves KMeans quality on high-dimensional data."
        ),
    )
    parser.add_argument(
        "--pca-whiten",
        dest="pca_whiten",
        action="store_true",
        help=(
            "Enable PCA whitening. OFF by default: with L2 re-normalisation it "
            "spreads samples uniformly and collapses the silhouette score."
        ),
    )
    parser.add_argument(
        "--no-batch-correct",
        dest="batch_correct",
        action="store_false",
        help="Disable per-slide mean subtraction (batch correction is ON by default)",
    )
    parser.add_argument(
        "--hdbscan-umap-components",
        type=int,
        default=15,
        help=(
            "UMAP dimensions used as input to HDBSCAN (default 15). "
            "Running HDBSCAN directly on high-D PCA space causes excessive noise "
            "due to the curse of dimensionality. Set to 0 to disable."
        ),
    )
    parser.set_defaults(mask_aware_pool=True, pca_whiten=False, batch_correct=True)
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = build_arg_parser()
    args = parser.parse_args()
    config = Phase3Config.from_namespace(args)

    try:
        summary = run_phase3(config)
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        LOGGER.error("Phase 3 failed: %s", exc)
        raise SystemExit(1) from exc

    LOGGER.info("Phase 3 completed successfully")
    LOGGER.info("Summary: %s", json.dumps(summary, indent=2, default=str))


def _prepare_output_dirs(config: Phase3Config) -> None:
    for subdir in ("crops", "features", "reports", "figures"):
        (config.output_dir / subdir).mkdir(parents=True, exist_ok=True)