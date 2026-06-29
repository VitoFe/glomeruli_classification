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
  --output-dir artifacts/phase2 \
  --model-size x \
  --epochs 50 \
  --batch 64 \
  --device 0 \
  --disable-mosaic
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

**Note:** The raw Ultralytics training output (logs, plots, weights) is saved by
 Ultralytics under `runs/segment/artifacts/phase2/yolo_run/train/` in the repository
 root. The best and last checkpoints are copied to `artifacts/phase2/weights/` automatically.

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

### Reproducing the full study

The single run above produces the canonical (hard-masked `dinov2-base`) result.
The robustness sweep, diagnostics report, and report figures are reproduced
end-to-end in `notebooks/phase3_walkthrough.ipynb`. It runs Phase 3 across eight
configurations — three masking modes and five additional backbones — then
aggregates them:

```bash
# Masking modes (canonical run uses the default --mask-mode hard)
uv run python -m src.phase3 --phase1-dir artifacts/phase1 --output-dir artifacts/phase3_hard
uv run python -m src.phase3 --phase1-dir artifacts/phase1 --output-dir artifacts/phase3_soft --mask-mode soft
uv run python -m src.phase3 --phase1-dir artifacts/phase1 --output-dir artifacts/phase3_none --mask-mode none

# Alternative backbones (--model-name)
uv run python -m src.phase3 --phase1-dir artifacts/phase1 --output-dir artifacts/phase3_large   --model-name facebook/dinov2-large
uv run python -m src.phase3 --phase1-dir artifacts/phase1 --output-dir artifacts/phase3_reg     --model-name facebook/dinov2-with-registers-base
uv run python -m src.phase3 --phase1-dir artifacts/phase1 --output-dir artifacts/phase3_dinov3  --model-name facebook/dinov3-vitb16-pretrain-lvd1689m
uv run python -m src.phase3 --phase1-dir artifacts/phase1 --output-dir artifacts/phase3_uni     --model-name MahmoodLab/UNI
uv run python -m src.phase3 --phase1-dir artifacts/phase1 --output-dir artifacts/phase3_h0mini  --model-name bioptimus/H0-mini

# Aggregate diagnostics (PC1 confounds, cross-model PC1 agreement, cluster/slide NMI)
uv run python src/phase3/diagnostics.py \
  --phase1-dir artifacts/phase1 \
  --runs \
    dinov2:artifacts/phase3_hard dinov3:artifacts/phase3_dinov3 large:artifacts/phase3_large \
    h0mini:artifacts/phase3_h0mini uni:artifacts/phase3_uni soft:artifacts/phase3_soft \
    none:artifacts/phase3_none reg:artifacts/phase3_reg \
  --base dinov2 \
  --report-out artifacts/phase3_diagnostics_report.md

# PC1 ordering strip used in the report
uv run python src/phase3/make_figures.py pc1-strip \
  --run-dir artifacts/phase3_hard --n 8 \
  --out artifacts/phase3_hard/figures/pc1_ordering_figure.png
```

The `UNI` and `H0-mini` backbones are gated on HuggingFace and require an
authenticated session (`huggingface-cli login`, or `notebook_login()` in the
notebook). 

### Output Structure

```text
artifacts/phase3/
  crops/
    <sample_id>.png          # masked, tight-cropped glomerulus (224×224)
  crops_index.csv
  features/
    embeddings.npy           # (N, 768) L2-normalised DINOv2 mask-pooled patch vectors
    feature_index.csv        # row order -> sample_id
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
