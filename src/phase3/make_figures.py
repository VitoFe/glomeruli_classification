"""
Phase 3 figure generator — PC1 ordering strip and cluster sample grids.

Regenerates the two composite figures used in the report directly from a phase3
run's saved outputs (embeddings + crops), with no manual crop upload needed.

1. PC1 ordering strip: N crops evenly spaced along the first principal component,
   arranged left-to-right with an "Increasing PC1" arrow — visualises the
   morphological axis (e.g. texture-rich -> smooth/sclerotic).

2. Cluster sample grid: a random sample of crops from a given cluster label
   (e.g. a HDBSCAN subgroup), arranged in a grid with slide-id labels — useful for
   visually inspecting a specific cluster of interest (e.g. the UNI subgroup).

Both subcommands write directly into <run_dir>/figures/, alongside the pipeline's
own UMAP/t-SNE scatter plots, so they're versioned with the rest of that run's
output rather than living only in chat history.

Usage:

    # PC1 ordering strip, 8 crops evenly spaced along PC1
    python diagnostics/make_figures.py pc1-strip \
        --run-dir artifacts/phase3_hard \
        --n 8 \
        --out artifacts/phase3_hard/figures/pc1_ordering_figure.png

    # Cluster sample grid: 8 random crops from HDBSCAN cluster 1
    python diagnostics/make_figures.py cluster-grid \
        --run-dir artifacts/phase3_uni \
        --cluster-label 1 \
        --label-column hdbscan_label \
        --n 8 \
        --seed 42 \
        --out artifacts/phase3_uni/figures/uni_subgroup_grid.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.decomposition import PCA

THUMB = 220
PAD = 14


def _load_font(size: int, bold: bool = False):
    candidates = [
        f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf",
        f"/usr/share/fonts/truetype/liberation/LiberationSans{'-Bold' if bold else '-Regular'}.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _pc1(run_dir: Path) -> pd.Series:
    emb = np.load(run_dir / "features" / "embeddings.npy")
    ids = pd.read_csv(run_dir / "features" / "feature_index.csv")["sample_id"]
    pc1 = PCA(n_components=2, random_state=42).fit_transform(emb)[:, 0]
    return pd.Series(pc1, index=ids, name="pc1")


def make_pc1_strip(run_dir: Path, n: int, out_path: Path) -> None:
    pc1 = _pc1(run_dir)
    order = np.argsort(pc1.values)
    picks_idx = order[np.linspace(0, len(order) - 1, n).astype(int)]
    sample_ids = pc1.index[picks_idx].tolist()

    crops_dir = run_dir / "crops"
    label_h, arrow_h = 70, 50

    W = n * THUMB + (n + 1) * PAD
    H = THUMB + label_h + arrow_h + PAD * 2
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    font = _load_font(16, bold=True)
    font_small = _load_font(13)

    x = PAD
    for sid in sample_ids:
        img_path = crops_dir / f"{sid}.png"
        img = Image.open(img_path).convert("RGB").resize((THUMB, THUMB), Image.LANCZOS)
        canvas.paste(img, (x, PAD))
        draw.rectangle([x, PAD, x + THUMB, PAD + THUMB], outline=(60, 60, 60), width=1)
        x += THUMB + PAD

    arrow_y = PAD + THUMB + 14
    draw.line([(PAD, arrow_y), (W - PAD, arrow_y)], fill=(30, 30, 30), width=3)
    draw.polygon(
        [(W - PAD - 4, arrow_y - 7), (W - PAD - 4, arrow_y + 7), (W - PAD + 10, arrow_y)],
        fill=(30, 30, 30),
    )
    draw.text((PAD, arrow_y + 10), "Increasing PC1 \u2192", font=font, fill=(20, 20, 20))

    label_y = PAD + THUMB + label_h
    left_label = "Texture-rich, capillary architecture preserved"
    right_label = "Smooth, homogeneous (sclerotic)"
    draw.text((PAD, label_y), left_label, font=font_small, fill=(40, 40, 40))
    bbox = draw.textbbox((0, 0), right_label, font=font_small)
    draw.text((W - PAD - (bbox[2] - bbox[0]), label_y), right_label, font=font_small, fill=(40, 40, 40))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Saved PC1 ordering strip ({n} crops, sample_ids={sample_ids}) -> {out_path}")


def make_cluster_grid(
    run_dir: Path,
    cluster_label: int,
    label_column: str,
    n: int,
    seed: int,
    out_path: Path,
    title: str | None = None,
) -> None:
    assign_path = run_dir / "reports" / "cluster_assignments.csv"
    assign = pd.read_csv(assign_path)
    if label_column not in assign.columns:
        raise KeyError(f"{label_column!r} not found in {assign_path} (columns: {list(assign.columns)})")

    members = assign[assign[label_column] == cluster_label]
    if members.empty:
        raise ValueError(f"No samples found with {label_column}=={cluster_label}")

    rng = np.random.default_rng(seed)
    n_pick = min(n, len(members))
    picks = rng.choice(members["sample_id"].values, size=n_pick, replace=False)

    n_slides_total = assign["slide_id"].nunique() if "slide_id" in assign.columns else None
    if title is None:
        pct = 100 * len(members) / len(assign)
        title = (
            f"{label_column}={cluster_label} \u2014 sample crops "
            f"(n={len(members)}, {pct:.0f}% of dataset)"
        )

    cols = min(4, n_pick)
    rows = (n_pick + cols - 1) // cols
    title_h, label_h = 60, 22

    W = cols * THUMB + (cols + 1) * PAD
    H = title_h + rows * (THUMB + label_h) + (rows + 1) * PAD
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    font_title = _load_font(18, bold=True)
    font_label = _load_font(12)

    draw.text((PAD, 16), title, font=font_title, fill=(20, 20, 20))

    crops_dir = run_dir / "crops"
    for idx, sid in enumerate(picks):
        r, c = divmod(idx, cols)
        x = PAD + c * (THUMB + PAD)
        y = title_h + PAD + r * (THUMB + label_h + PAD)

        img = Image.open(crops_dir / f"{sid}.png").convert("RGB").resize((THUMB, THUMB), Image.LANCZOS)
        canvas.paste(img, (x, y))
        draw.rectangle([x, y, x + THUMB, y + THUMB], outline=(60, 60, 60), width=1)

        bbox = draw.textbbox((0, 0), sid, font=font_label)
        lw = bbox[2] - bbox[0]
        draw.text((x + (THUMB - lw) / 2, y + THUMB + 3), sid, font=font_label, fill=(60, 60, 60))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Saved cluster grid ({label_column}={cluster_label}, n={n_pick}) -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("pc1-strip", help="Generate the PC1 ordering strip figure")
    p1.add_argument("--run-dir", required=True, type=Path)
    p1.add_argument("--n", type=int, default=8)
    p1.add_argument("--out", required=True, type=Path)

    p2 = sub.add_parser("cluster-grid", help="Generate a sample grid for one cluster")
    p2.add_argument("--run-dir", required=True, type=Path)
    p2.add_argument("--cluster-label", required=True, type=int)
    p2.add_argument("--label-column", default="hdbscan_label", choices=["hdbscan_label", "kmeans_label"])
    p2.add_argument("--n", type=int, default=8)
    p2.add_argument("--seed", type=int, default=42)
    p2.add_argument("--out", required=True, type=Path)
    p2.add_argument("--title", default=None)

    args = parser.parse_args()

    if args.command == "pc1-strip":
        make_pc1_strip(args.run_dir, args.n, args.out)
    elif args.command == "cluster-grid":
        make_cluster_grid(
            args.run_dir, args.cluster_label, args.label_column, args.n, args.seed, args.out, args.title
        )


if __name__ == "__main__":
    main()
