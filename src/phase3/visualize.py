from __future__ import annotations

import csv
import logging
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .config import Phase3Config

LOGGER = logging.getLogger("phase3")

_THUMB_SIZE = 64
_MAX_PER_ROW = 8
_MAX_MONTAGE_IMAGES = 32  # 4 rows × 8 cols


def run_visualization(config: Phase3Config) -> None:
    """Generate UMAP/t-SNE scatter plots colored by cluster + per-cluster image montages."""
    import matplotlib
    matplotlib.use("Agg")

    figures_dir = config.output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    proj_path = config.output_dir / "reports" / "projection_2d.csv"
    assign_path = config.output_dir / "reports" / "cluster_assignments.csv"
    crops_index_path = config.output_dir / "crops_index.csv"

    if not assign_path.exists():
        LOGGER.warning("cluster_assignments.csv not found — skipping visualization")
        return

    assign_rows = _read_csv(assign_path)
    crops_rows = _read_csv(crops_index_path) if crops_index_path.exists() else []
    crops_lookup = {r["sample_id"]: r for r in crops_rows}

    # Detect which cluster label columns are populated
    cluster_cols = _detect_cluster_cols(assign_rows)

    # Scatter plots — only if projection file exists
    if proj_path.exists():
        proj_rows = _read_csv(proj_path)
        proj_methods = _detect_proj_methods(proj_rows)
        assign_lookup = {r["sample_id"]: r for r in assign_rows}
        _make_scatter_plots(proj_rows, assign_lookup, proj_methods, cluster_cols, figures_dir)

    # Per-cluster image montages
    primary_col = "kmeans_label" if "kmeans_label" in cluster_cols else (
        cluster_cols[0] if cluster_cols else None
    )
    if primary_col and crops_lookup:
        _make_cluster_montages(config, assign_rows, crops_lookup, primary_col, figures_dir)


def _make_scatter_plots(
    proj_rows: list[dict[str, str]],
    assign_lookup: dict[str, dict[str, str]],
    proj_methods: list[str],
    cluster_cols: list[str],
    figures_dir: Path,
) -> None:
    import matplotlib
    import matplotlib.pyplot as plt

    _TAB10 = matplotlib.colormaps["tab10"]
    _TAB10_COLORS = [_TAB10(i / 10.0) for i in range(10)]

    sids = [r["sample_id"] for r in proj_rows]

    for method in proj_methods:
        xs = np.array([float(r[f"{method}_x"]) for r in proj_rows])
        ys = np.array([float(r[f"{method}_y"]) for r in proj_rows])

        for col in cluster_cols:
            labels = np.array(
                [int(assign_lookup.get(s, {}).get(col, -1)) for s in sids]
            )
            unique_labels = sorted(set(labels.tolist()))

            fig, ax = plt.subplots(figsize=(10, 8))
            for lbl in unique_labels:
                mask = labels == lbl
                color = "lightgray" if lbl == -1 else _TAB10_COLORS[lbl % 10]
                name = "noise" if lbl == -1 else f"Cluster {lbl}"
                ax.scatter(
                    xs[mask], ys[mask],
                    c=[color], label=name,
                    alpha=0.75, s=18, edgecolors="none",
                )

            alg = col.replace("_label", "")
            ax.set_title(f"{method.upper()} — colored by {alg} cluster")
            ax.set_xlabel(f"{method.upper()} dim 1")
            ax.set_ylabel(f"{method.upper()} dim 2")
            ax.legend(markerscale=2, bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
            plt.tight_layout()

            out_path = figures_dir / f"{method}_{alg}.png"
            fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
            plt.close(fig)
            LOGGER.info("Saved scatter: %s", out_path)


def _make_cluster_montages(
    config: Phase3Config,
    assign_rows: list[dict[str, str]],
    crops_lookup: dict[str, dict[str, str]],
    label_col: str,
    figures_dir: Path,
) -> None:
    import matplotlib.pyplot as plt

    montages_dir = figures_dir / "cluster_montages"
    montages_dir.mkdir(parents=True, exist_ok=True)

    cluster_samples: dict[int, list[str]] = defaultdict(list)
    for row in assign_rows:
        lbl_str = row.get(label_col, "")
        if lbl_str == "":
            continue
        cluster_samples[int(lbl_str)].append(row["sample_id"])

    for lbl, sids in sorted(cluster_samples.items()):
        if lbl == -1:
            continue

        images: list[np.ndarray] = []
        for sid in sids[:_MAX_MONTAGE_IMAGES]:
            info = crops_lookup.get(sid)
            if info is None:
                continue
            crop_path = config.output_dir / info["crop_path"].replace("\\", "/")
            img = cv2.imread(str(crop_path))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            images.append(cv2.resize(img, (_THUMB_SIZE, _THUMB_SIZE)))

        if not images:
            continue

        cols = min(_MAX_PER_ROW, len(images))
        rows_count = (len(images) + cols - 1) // cols

        fig, axes = plt.subplots(rows_count, cols, figsize=(cols * 1.2, rows_count * 1.2))

        # Normalise axes to always be 2-D array
        if rows_count == 1 and cols == 1:
            axes = np.array([[axes]])
        elif rows_count == 1:
            axes = axes[np.newaxis, :]
        elif cols == 1:
            axes = axes[:, np.newaxis]

        for idx, img in enumerate(images):
            r, c = divmod(idx, cols)
            axes[r, c].imshow(img)
            axes[r, c].axis("off")

        for idx in range(len(images), rows_count * cols):
            r, c = divmod(idx, cols)
            axes[r, c].axis("off")

        fig.suptitle(
            f"Cluster {lbl}  ({len(sids)} samples, showing {len(images)})",
            fontsize=9,
        )
        plt.tight_layout()

        out_path = montages_dir / f"cluster_{lbl}.png"
        fig.savefig(str(out_path), dpi=120, bbox_inches="tight")
        plt.close(fig)
        LOGGER.info("Saved montage: %s", out_path)


def _detect_cluster_cols(assign_rows: list[dict[str, str]]) -> list[str]:
    if not assign_rows:
        return []
    cols = []
    for col in ("kmeans_label", "hdbscan_label"):
        if assign_rows[0].get(col, "") != "":
            cols.append(col)
    return cols


def _detect_proj_methods(proj_rows: list[dict[str, str]]) -> list[str]:
    if not proj_rows:
        return []
    methods = []
    for m in ("umap", "tsne"):
        if f"{m}_x" in proj_rows[0]:
            methods.append(m)
    return methods


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))
