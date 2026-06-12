# glomeruli_classification

## Environment Setup

This project is configured as a non-package uv project.
From repository root:

```bash
uv lock
uv sync --locked
```

Optional stain extra (to use tiatoolbox backend):

```bash
uv sync --locked --extra stain
```

If tiatoolbox is not available, Phase 1 falls back to NumPy Macenko.

The dataset should be made available inside a folder called `glomeruli_grading`.

## Phase 1

Phase 1 does the following:

- parses ASAP XML annotations
- extracts glomerulus-centered patches from SVS files
- applies stain normalization (Macenko)
- exports YOLO segmentation labels and dataset structure
- writes metadata and summary reports

### Usage

Full Run:

```bash
uv run python -m src.phase1 \
  --input-dir glomeruli_grading \
  --output-dir artifacts/phase1 \
  --disable-raw-export
```

Generate overlays to visually inspect mask alignment:

```bash
uv run python -m src.phase1.visualize \
  --metadata-csv artifacts/phase1/reports/phase1_metadata.csv \
  --output-dir artifacts/phase1/qa_overlays \
  --max-samples 24
```

### Output Structure

After a run, output directory contains:

```text
artifacts/phase1/
  annotations/
    annotation_index.csv
  masks/
    <sample_id>.png
  reports/
    phase1_metadata.csv
    phase1_summary.json
    slide_split.json
  yolo_dataset/
    data.yaml
    images/
      train/
      val/
    labels/
      train/
      val/
```

Meaning of key report files:

- phase1_summary.json: run-level statistics and configuration summary
- phase1_metadata.csv: per-sample details, including relative artifact paths
- slide_split.json: train/val split at slide level

## Phase 2

Phase 2 does the following:

- trains YOLOv8-seg on the YOLO dataset produced by Phase 1
- runs inference on validation samples to produce predicted masks
- evaluates performance (mAP@50, Dice, IoU)

### Usage

```bash
uv run python -m src.phase2 \
  --phase1-dir artifacts/phase1 \
  --output-dir artifacts/phase2
```

### Output Structure

```text
artifacts/phase2/
  weights/
    best.pt
    last.pt
  predictions/
    <sample_id>_pred_mask.png
  reports/
    phase2_metadata.csv
    phase2_summary.json
  yolo_run/
    train/
```

## Phase 3

Phase 3 does the following:

- builds masked, tight-cropped glomerulus images from Phase 1 GT masks (background zeroed)
- extracts high-dimensional feature vectors using DINOv2 (ViT-B/14, `facebook/dinov2-base`)
- clusters features with KMeans (default k=6, targeting necrotization stages A–F) and HDBSCAN
- validates cluster quality with silhouette scores and a KMeans k-sweep (k=2..10)
- projects embeddings to 2D with UMAP and t-SNE for visual inspection
- generates scatter plots and per-cluster image montages

DINOv2 model weights are downloaded automatically from HuggingFace on first run.

### Usage

Full run (both KMeans + HDBSCAN, both UMAP + t-SNE):

```bash
uv run python -m src.phase3 \
  --phase1-dir artifacts/phase1 \
  --output-dir artifacts/phase3
```

Quick smoke test (16 samples only):

```bash
uv run python -m src.phase3 \
  --phase1-dir artifacts/phase1 \
  --output-dir artifacts/phase3 \
  --dry-run
```

KMeans only, CPU, custom k:

```bash
uv run python -m src.phase3 \
  --phase1-dir artifacts/phase1 \
  --cluster-method kmeans \
  --reducer tsne \
  --n-clusters 6 \
  --device cpu
```

### Output Structure

```text
artifacts/phase3/
  crops/
    <sample_id>.png          # masked, tight-cropped glomerulus (224×224)
  crops_index.csv
  features/
    embeddings.npy           # (N, 768) L2-normalised DINOv2 CLS vectors
    feature_index.csv        # row order → sample_id
  reports/
    cluster_assignments.csv  # per-sample kmeans_label, hdbscan_label
    projection_2d.csv        # umap_x/y and/or tsne_x/y per sample
    phase3_summary.json      # silhouette scores, k-sweep, config echo
  figures/
    umap_kmeans.png
    umap_hdbscan.png
    tsne_kmeans.png
    tsne_hdbscan.png
    cluster_montages/
      cluster_0.png
      cluster_1.png
      ...
```

Meaning of key report files:

- phase3_summary.json: silhouette per method, k-sweep silhouettes, cluster sizes, n_samples, config echo
- cluster_assignments.csv: per-sample cluster labels for all methods run
- projection_2d.csv: 2D embedding coordinates for scatter visualizations
