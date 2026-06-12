from __future__ import annotations

import csv
import logging
from pathlib import Path

import numpy as np

from .config import Phase3Config

LOGGER = logging.getLogger("phase3")


def run_reduction(
    config: Phase3Config,
    embeddings: np.ndarray,
    sample_ids: list[str],
) -> dict[str, np.ndarray]:
    """Project embeddings to 2D with UMAP and/or t-SNE.

    Returns a dict mapping method name -> (N, 2) coordinate array.
    Also writes reports/projection_2d.csv.
    """
    projections: dict[str, np.ndarray] = {}

    if config.reducer in ("umap", "both"):
        coords = _run_umap(embeddings, config.random_state)
        if coords is not None:
            projections["umap"] = coords

    if config.reducer in ("tsne", "both"):
        coords = _run_tsne(embeddings, config.random_state, len(sample_ids))
        projections["tsne"] = coords

    reports_dir = config.output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    proj_path = reports_dir / "projection_2d.csv"
    _write_projection_csv(sample_ids, projections, proj_path)
    LOGGER.info("Wrote projection_2d.csv to %s", proj_path)

    return projections


def run_umap(
    embeddings: np.ndarray,
    random_state: int,
    n_components: int = 2,
) -> np.ndarray | None:
    """Run UMAP to `n_components` dimensions. Returns None if umap is unavailable."""
    LOGGER.info(
        "Running UMAP %d-D projection on %d samples", n_components, len(embeddings)
    )
    try:
        import umap as umap_module

        reducer = umap_module.UMAP(n_components=n_components, random_state=random_state)
        coords = reducer.fit_transform(embeddings)
        LOGGER.info("UMAP done, shape=%s", coords.shape)
        return coords
    except Exception as exc:
        LOGGER.warning("UMAP failed: %s", exc)
        return None


def _run_umap(embeddings: np.ndarray, random_state: int) -> np.ndarray | None:
    return run_umap(embeddings, random_state, n_components=2)


def _run_tsne(
    embeddings: np.ndarray, random_state: int, n_samples: int
) -> np.ndarray:
    LOGGER.info("Running t-SNE 2D projection on %d samples", n_samples)
    from sklearn.manifold import TSNE

    perplexity = min(30, max(5, n_samples - 1))
    tsne = TSNE(n_components=2, random_state=random_state, perplexity=perplexity)
    coords = tsne.fit_transform(embeddings)
    LOGGER.info("t-SNE done, shape=%s", coords.shape)
    return coords


def _write_projection_csv(
    sample_ids: list[str],
    projections: dict[str, np.ndarray],
    path: Path,
) -> None:
    rows: list[dict] = []
    for i, sid in enumerate(sample_ids):
        row: dict = {"sample_id": sid}
        for method, coords in projections.items():
            row[f"{method}_x"] = float(coords[i, 0])
            row[f"{method}_y"] = float(coords[i, 1])
        rows.append(row)

    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
