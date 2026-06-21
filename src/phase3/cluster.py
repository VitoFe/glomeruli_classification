from __future__ import annotations

import csv
import logging
from pathlib import Path

import numpy as np

from .config import Phase3Config

LOGGER = logging.getLogger("phase3")

# KMeans k-sweep range
_K_SWEEP_MIN = 2
_K_SWEEP_MAX = 10


def run_clustering(
    config: Phase3Config,
    embeddings: np.ndarray,
    sample_ids: list[str],
    crops_index: list[dict[str, str]],
    hdbscan_coords: np.ndarray | None = None,
) -> dict:
    """Run KMeans and/or HDBSCAN, compute silhouette scores, write outputs.

    Args:
        embeddings:      Pre-processed embeddings (PCA space). Used by KMeans.
        hdbscan_coords:  Optional low-dimensional UMAP embedding to use for
                         HDBSCAN instead of the high-dimensional PCA space.
                         Passing UMAP coords eliminates the concentration-of-
                         measure effect that causes excessive noise labels.

    Returns a summary dict with per-method metrics.
    """
    from sklearn.metrics import silhouette_score

    meta_lookup = {r["sample_id"]: r for r in crops_index}

    results: dict = {}
    kmeans_labels: np.ndarray | None = None
    hdbscan_labels: np.ndarray | None = None

    if config.cluster_method in ("kmeans", "both"):
        kmeans_labels, results["kmeans"] = _run_kmeans(
            embeddings, config.n_clusters, config.random_state, silhouette_score
        )

    if config.cluster_method in ("hdbscan", "both"):
        # Use low-dim UMAP coords when available; fall back to PCA embeddings.
        hdb_input = hdbscan_coords if hdbscan_coords is not None else embeddings
        hdbscan_labels, results["hdbscan"] = _run_hdbscan(hdb_input, silhouette_score)

    if config.cluster_method in ("kmeans", "hdbscan", "both"):
        # Record which space each silhouette was computed in. KMeans runs on the
        # preprocessed PCA embeddings; HDBSCAN runs on the UMAP coords (when
        # provided). The two silhouettes are therefore NOT directly comparable.
        if "kmeans" in results:
            results["kmeans"]["space"] = f"pca/proc ({embeddings.shape[1]}-D)"
        if "hdbscan" in results:
            if hdbscan_coords is not None:
                results["hdbscan"]["space"] = f"umap ({hdbscan_coords.shape[1]}-D)"
            else:
                results["hdbscan"]["space"] = f"pca/proc ({embeddings.shape[1]}-D)"

    rows = _build_assignment_rows(sample_ids, meta_lookup, kmeans_labels, hdbscan_labels)

    reports_dir = config.output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    assignments_path = reports_dir / "cluster_assignments.csv"
    _write_csv(rows, assignments_path)
    LOGGER.info("Wrote cluster_assignments.csv to %s", assignments_path)

    return results


# ---------------------------------------------------------------------------
# Pre-processing (shared by clustering AND dimensionality reduction)
# ---------------------------------------------------------------------------

def preprocess_embeddings(
    config: Phase3Config,
    embeddings: np.ndarray,
    sample_ids: list[str],
    crops_index: list[dict[str, str]],
) -> np.ndarray:
    """Apply batch correction and/or (whitened) PCA, then L2 re-normalise.

    Pipeline:
      1. Per-slide mean subtraction  (if config.batch_correct)
      2. PCA, optionally whitened     (if config.pca_components > 0)
      3. L2 re-normalisation
    """
    meta_lookup = {r["sample_id"]: r for r in crops_index}
    slide_ids = [meta_lookup.get(sid, {}).get("slide_id", "") for sid in sample_ids]

    X = embeddings.astype(np.float32).copy()

    if config.batch_correct:
        X = _subtract_slide_mean(X, slide_ids)
        LOGGER.info("Applied per-slide mean subtraction (%d slides)", len(set(slide_ids)))

    if config.pca_components > 0:
        n_components = min(config.pca_components, X.shape[0] - 1, X.shape[1])
        X = _apply_pca(X, n_components, config.random_state, config.pca_whiten)
        LOGGER.info(
            "Applied PCA: %d dims → %d components (whiten=%s)",
            embeddings.shape[1],
            n_components,
            config.pca_whiten,
        )

    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (X / norms).astype(np.float32)


def _subtract_slide_mean(X: np.ndarray, slide_ids: list[str]) -> np.ndarray:
    """Subtract per-slide centroid from each sample's embedding."""
    X = X.copy()
    unique_slides = set(slide_ids)
    for slide in unique_slides:
        idx = [i for i, s in enumerate(slide_ids) if s == slide]
        if not idx:
            continue
        mean_vec = X[idx].mean(axis=0)
        X[idx] -= mean_vec
    return X


def _apply_pca(
    X: np.ndarray, n_components: int, random_state: int, whiten: bool
) -> np.ndarray:
    from sklearn.decomposition import PCA

    pca = PCA(n_components=n_components, random_state=random_state, whiten=whiten)
    return pca.fit_transform(X)


# ---------------------------------------------------------------------------
# Clustering algorithms
# ---------------------------------------------------------------------------

def _run_kmeans(
    embeddings: np.ndarray,
    n_clusters: int,
    random_state: int,
    silhouette_score,
) -> tuple[np.ndarray, dict]:
    from sklearn.cluster import KMeans

    LOGGER.info("Running KMeans k=%d", n_clusters)
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
    labels = km.fit_predict(embeddings)
    sil = _safe_silhouette(embeddings, labels, silhouette_score)
    sizes = _cluster_sizes(labels)
    LOGGER.info("KMeans silhouette=%.4f, sizes=%s", sil, sizes)

    # Silhouette sweep over k = 2..10 (capped by sample count)
    sweep: dict[str, float] = {}
    max_k = min(_K_SWEEP_MAX, len(embeddings) - 1)
    LOGGER.info("KMeans k-sweep (%d..%d)", _K_SWEEP_MIN, max_k)
    for k in range(_K_SWEEP_MIN, max_k + 1):
        km_k = KMeans(n_clusters=k, random_state=random_state, n_init="auto")
        lbls_k = km_k.fit_predict(embeddings)
        sweep[str(k)] = _safe_silhouette(embeddings, lbls_k, silhouette_score)
    LOGGER.info("K-sweep silhouettes: %s", sweep)

    summary = {
        "silhouette": sil,
        "cluster_sizes": sizes,
        "k_sweep_silhouette": sweep,
    }
    return labels, summary


def _run_hdbscan(embeddings: np.ndarray, silhouette_score) -> tuple[np.ndarray, dict]:
    from sklearn.cluster import HDBSCAN

    n = len(embeddings)
    # Scale min_cluster_size to ~3% of the dataset (min 5, max 30).
    # In the low-dimensional UMAP space this gives well-populated clusters
    # without being so large that meaningful groups get absorbed.
    min_cs = max(5, min(30, n // 33))
    LOGGER.info(
        "Running HDBSCAN on %d-D input (n=%d, min_cluster_size=%d)",
        embeddings.shape[1],
        n,
        min_cs,
    )
    hdb = HDBSCAN(min_cluster_size=min_cs, min_samples=1, cluster_selection_epsilon=0.0)
    labels = hdb.fit_predict(embeddings)

    n_found = len(set(labels.tolist()) - {-1})
    n_noise = int((labels == -1).sum())
    LOGGER.info("HDBSCAN found %d clusters, %d noise points", n_found, n_noise)

    valid_mask = labels != -1
    if valid_mask.sum() > 1 and len(set(labels[valid_mask].tolist())) > 1:
        sil = _safe_silhouette(embeddings[valid_mask], labels[valid_mask], silhouette_score)
    else:
        sil = 0.0

    LOGGER.info("HDBSCAN silhouette=%.4f", sil)
    summary = {
        "silhouette": sil,
        "n_clusters_found": n_found,
        "n_noise": n_noise,
        "cluster_sizes": _cluster_sizes(labels),
    }
    return labels, summary


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_silhouette(
    embeddings: np.ndarray,
    labels: np.ndarray,
    silhouette_score,
) -> float:
    unique = set(labels.tolist())
    if len(unique) < 2:
        return 0.0
    try:
        return float(silhouette_score(embeddings, labels))
    except Exception:
        return 0.0


def _build_assignment_rows(
    sample_ids: list[str],
    meta_lookup: dict[str, dict],
    kmeans_labels: np.ndarray | None,
    hdbscan_labels: np.ndarray | None,
) -> list[dict]:
    rows = []
    for i, sid in enumerate(sample_ids):
        meta = meta_lookup.get(sid, {})
        rows.append(
            {
                "sample_id": sid,
                "slide_id": meta.get("slide_id", ""),
                "split": meta.get("split", ""),
                "kmeans_label": int(kmeans_labels[i]) if kmeans_labels is not None else "",
                "hdbscan_label": int(hdbscan_labels[i]) if hdbscan_labels is not None else "",
            }
        )
    return rows


def _cluster_sizes(labels: np.ndarray) -> dict[str, int]:
    unique, counts = np.unique(labels, return_counts=True)
    return {str(int(u)): int(c) for u, c in zip(unique, counts)}


def _write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)