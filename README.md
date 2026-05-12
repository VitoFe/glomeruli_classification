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
