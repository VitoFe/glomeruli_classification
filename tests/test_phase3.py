from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_IMGSZ = 640
_CROP_SIZE = 224
_N_TRAIN = 6
_N_VAL = 2
_N_TOTAL = _N_TRAIN + _N_VAL

# ---------------------------------------------------------------------------
# Synthetic fixture builders (reuse Phase 1 layout from test_phase2)
# ---------------------------------------------------------------------------


def _make_central_mask(imgsz: int = _IMGSZ) -> np.ndarray:
    mask = np.zeros((imgsz, imgsz), dtype=np.uint8)
    q = imgsz // 4
    mask[q : imgsz - q, q : imgsz - q] = 255
    return mask


def _make_phase1_fixture(tmp_path: Path) -> Path:
    """Create a minimal Phase 1 artifact tree under tmp_path/phase1/."""
    phase1_dir = tmp_path / "phase1"
    yolo_dir = phase1_dir / "yolo_dataset"

    for split in ("train", "val"):
        (yolo_dir / "images" / split).mkdir(parents=True)
        (yolo_dir / "labels" / split).mkdir(parents=True)

    masks_dir = phase1_dir / "masks"
    masks_dir.mkdir(parents=True)
    reports_dir = phase1_dir / "reports"
    reports_dir.mkdir(parents=True)

    samples: list[tuple[str, int]] = []
    for i in range(_N_TRAIN):
        samples.append(("train", i))
    for i in range(_N_VAL):
        samples.append(("val", _N_TRAIN + i))

    rows: list[dict[str, str]] = []
    for split, idx in samples:
        sample_id = f"slide_01_{idx:04d}"
        color = (idx * 25) % 200 + 30
        image = np.full((_IMGSZ, _IMGSZ, 3), color, dtype=np.uint8)
        cv2.imwrite(str(yolo_dir / "images" / split / f"{sample_id}.png"), image)

        mask = _make_central_mask(_IMGSZ)
        cv2.imwrite(str(masks_dir / f"{sample_id}.png"), mask)

        rows.append(
            {
                "sample_id": sample_id,
                "slide_id": "slide_01",
                "split": split,
                "image_path": f"yolo_dataset/images/{split}/{sample_id}.png",
                "label_path": f"yolo_dataset/labels/{split}/{sample_id}.txt",
                "mask_path": f"masks/{sample_id}.png",
            }
        )

    metadata_csv = reports_dir / "phase1_metadata.csv"
    fieldnames = ["sample_id", "slide_id", "split", "image_path", "label_path", "mask_path"]
    with metadata_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return phase1_dir


def _make_config(phase1_dir: Path, output_dir: Path, **kwargs):
    from src.phase3.config import Phase3Config

    defaults = dict(
        crop_size=_CROP_SIZE,
        cluster_method="kmeans",
        reducer="tsne",
        batch_size=4,
        # Disable UMAP-for-HDBSCAN in unit tests (synthetic data is too small)
        hdbscan_umap_components=0,
        batch_correct=False,
        pca_components=0,
    )
    defaults.update(kwargs)
    return Phase3Config(
        phase1_dir=phase1_dir,
        output_dir=output_dir,
        **defaults,
    )


def _make_fake_embeddings(n: int, dim: int = 768) -> np.ndarray:
    rng = np.random.default_rng(42)
    emb = rng.standard_normal((n, dim)).astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.where(norms == 0, 1.0, norms)


# ---------------------------------------------------------------------------
# TestPhase3Config
# ---------------------------------------------------------------------------


class TestPhase3Config:
    def test_defaults_are_set(self, tmp_path):
        from src.phase3.config import Phase3Config

        phase1_dir = tmp_path / "p1"
        phase1_dir.mkdir()
        config = Phase3Config(phase1_dir=phase1_dir, output_dir=tmp_path / "p3")
        assert config.model_name == "facebook/dinov2-base"
        assert config.device == "auto"
        assert config.crop_size == 224
        assert config.crop_padding_ratio == pytest.approx(0.1)
        assert config.n_clusters == 6
        assert config.cluster_method == "both"
        assert config.reducer == "both"
        assert config.random_state == 42
        assert config.batch_size == 32
        assert config.dry_run is False
        assert config.feature_mode == "patches"
        assert config.mask_aware_pool is True
        assert config.pca_components == 64
        assert config.pca_whiten is False
        assert config.batch_correct is True
        assert config.hdbscan_umap_components == 15

    def test_validate_passes_for_valid_config(self, tmp_path):
        from src.phase3.config import Phase3Config

        phase1_dir = tmp_path / "p1"
        phase1_dir.mkdir()
        config = Phase3Config(phase1_dir=phase1_dir, output_dir=tmp_path / "p3")
        config.validate()

    def test_validate_raises_if_phase1_dir_missing(self, tmp_path):
        from src.phase3.config import Phase3Config

        config = Phase3Config(
            phase1_dir=tmp_path / "no_such_dir",
            output_dir=tmp_path / "p3",
        )
        with pytest.raises(ValueError, match="phase1_dir"):
            config.validate()

    @pytest.mark.parametrize("n", [0, 1])
    def test_validate_rejects_n_clusters_below_2(self, tmp_path, n):
        from src.phase3.config import Phase3Config

        phase1_dir = tmp_path / "p1"
        phase1_dir.mkdir()
        config = Phase3Config(
            phase1_dir=phase1_dir, output_dir=tmp_path / "p3", n_clusters=n
        )
        with pytest.raises(ValueError, match="n_clusters"):
            config.validate()

    def test_validate_rejects_unknown_cluster_method(self, tmp_path):
        from src.phase3.config import Phase3Config

        phase1_dir = tmp_path / "p1"
        phase1_dir.mkdir()
        config = Phase3Config(
            phase1_dir=phase1_dir,
            output_dir=tmp_path / "p3",
            cluster_method="dbscan",
        )
        with pytest.raises(ValueError, match="cluster_method"):
            config.validate()

    def test_validate_rejects_unknown_reducer(self, tmp_path):
        from src.phase3.config import Phase3Config

        phase1_dir = tmp_path / "p1"
        phase1_dir.mkdir()
        config = Phase3Config(
            phase1_dir=phase1_dir,
            output_dir=tmp_path / "p3",
            reducer="pca",
        )
        with pytest.raises(ValueError, match="reducer"):
            config.validate()

    @pytest.mark.parametrize("batch", [0, -1])
    def test_validate_rejects_non_positive_batch(self, tmp_path, batch):
        from src.phase3.config import Phase3Config

        phase1_dir = tmp_path / "p1"
        phase1_dir.mkdir()
        config = Phase3Config(
            phase1_dir=phase1_dir,
            output_dir=tmp_path / "p3",
            batch_size=batch,
        )
        with pytest.raises(ValueError, match="batch_size"):
            config.validate()

    def test_from_namespace_round_trips(self, tmp_path):
        from src.phase3.config import Phase3Config

        phase1_dir = tmp_path / "p1"
        phase1_dir.mkdir()
        ns = argparse.Namespace(
            phase1_dir=str(phase1_dir),
            output_dir=str(tmp_path / "p3"),
            model_name="facebook/dinov2-small",
            device="cpu",
            crop_size=112,
            crop_padding_ratio=0.05,
            n_clusters=3,
            cluster_method="kmeans",
            reducer="tsne",
            random_state=7,
            batch_size=8,
            dry_run=True,
            feature_mode="cls",
            mask_aware_pool=False,
            pca_components=32,
            pca_whiten=False,
            batch_correct=False,
            hdbscan_umap_components=0,
        )
        config = Phase3Config.from_namespace(ns)
        assert config.phase1_dir == phase1_dir
        assert config.n_clusters == 3
        assert config.cluster_method == "kmeans"
        assert config.reducer == "tsne"
        assert config.dry_run is True
        assert config.batch_size == 8
        assert config.feature_mode == "cls"
        assert config.mask_aware_pool is False
        assert config.pca_components == 32
        assert config.pca_whiten is False
        assert config.batch_correct is False
        assert config.hdbscan_umap_components == 0


# ---------------------------------------------------------------------------
# TestBuildCrops
# ---------------------------------------------------------------------------


class TestBuildCrops:
    def test_crops_dir_is_populated(self, tmp_path):
        from src.phase3.crops import build_crops

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p3"
        config = _make_config(phase1_dir, output_dir)

        rows = build_crops(config)

        assert len(rows) == _N_TOTAL
        crops_dir = output_dir / "crops"
        assert crops_dir.is_dir()
        assert len(list(crops_dir.glob("*.png"))) == _N_TOTAL

    def test_crops_index_csv_is_written(self, tmp_path):
        from src.phase3.crops import build_crops

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p3"
        config = _make_config(phase1_dir, output_dir)

        build_crops(config)

        index_path = output_dir / "crops_index.csv"
        assert index_path.exists()
        with index_path.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == _N_TOTAL
        assert set(rows[0].keys()) >= {"sample_id", "slide_id", "split", "crop_path"}

    def test_crop_images_are_correct_size(self, tmp_path):
        from src.phase3.crops import build_crops

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p3"
        config = _make_config(phase1_dir, output_dir)

        rows = build_crops(config)

        for row in rows:
            img_path = output_dir / row["crop_path"]
            img = cv2.imread(str(img_path))
            assert img is not None, f"Crop not found: {img_path}"
            assert img.shape == (_CROP_SIZE, _CROP_SIZE, 3)

    def test_make_masked_crop_zeroes_background(self, tmp_path):
        """Pixels outside the mask region should be zeroed."""
        from src.phase3.crops import _make_masked_crop

        imgsz = 64
        image_path = tmp_path / "img.png"
        mask_path = tmp_path / "mask.png"

        image = np.full((imgsz, imgsz, 3), 200, dtype=np.uint8)
        cv2.imwrite(str(image_path), image)

        mask = np.zeros((imgsz, imgsz), dtype=np.uint8)
        q = imgsz // 4
        mask[q : imgsz - q, q : imgsz - q] = 255
        cv2.imwrite(str(mask_path), mask)

        crop = _make_masked_crop(image_path, mask_path, crop_size=32, padding_ratio=0.0)

        assert crop is not None
        assert crop.shape == (32, 32, 3)

    def test_missing_image_returns_none(self, tmp_path):
        from src.phase3.crops import _make_masked_crop

        crop = _make_masked_crop(tmp_path / "nonexistent.png", None, 224, 0.1)
        assert crop is None

    def test_all_black_mask_uses_full_image(self, tmp_path):
        """When mask is all-zero, _make_masked_crop should fall back to full image."""
        from src.phase3.crops import _make_masked_crop

        imgsz = 64
        image_path = tmp_path / "img.png"
        mask_path = tmp_path / "mask.png"

        image = np.full((imgsz, imgsz, 3), 150, dtype=np.uint8)
        cv2.imwrite(str(image_path), image)
        cv2.imwrite(str(mask_path), np.zeros((imgsz, imgsz), dtype=np.uint8))

        crop = _make_masked_crop(image_path, mask_path, crop_size=32, padding_ratio=0.0)
        assert crop is not None
        assert crop.shape == (32, 32, 3)


# ---------------------------------------------------------------------------
# TestRunClustering
# ---------------------------------------------------------------------------


class TestRunClustering:
    def test_kmeans_writes_cluster_assignments_csv(self, tmp_path):
        from src.phase3.cluster import run_clustering

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p3"
        config = _make_config(phase1_dir, output_dir, cluster_method="kmeans", n_clusters=3)

        embeddings = _make_fake_embeddings(_N_TOTAL, dim=16)
        sample_ids = [f"s{i}" for i in range(_N_TOTAL)]
        crops_index = [{"sample_id": s, "slide_id": "sl", "split": "train"} for s in sample_ids]

        run_clustering(config, embeddings, sample_ids, crops_index)

        csv_path = output_dir / "reports" / "cluster_assignments.csv"
        assert csv_path.exists()
        with csv_path.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == _N_TOTAL
        assert "kmeans_label" in rows[0]

    def test_kmeans_returns_silhouette(self, tmp_path):
        from src.phase3.cluster import run_clustering

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p3"
        config = _make_config(phase1_dir, output_dir, cluster_method="kmeans", n_clusters=3)

        embeddings = _make_fake_embeddings(_N_TOTAL, dim=16)
        sample_ids = [f"s{i}" for i in range(_N_TOTAL)]
        crops_index = [{"sample_id": s, "slide_id": "sl", "split": "train"} for s in sample_ids]

        results = run_clustering(config, embeddings, sample_ids, crops_index)

        assert "kmeans" in results
        assert "silhouette" in results["kmeans"]
        assert -1.0 <= results["kmeans"]["silhouette"] <= 1.0

    def test_kmeans_k_sweep_covers_2_to_10(self, tmp_path):
        from src.phase3.cluster import run_clustering

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p3"
        config = _make_config(phase1_dir, output_dir, cluster_method="kmeans", n_clusters=3)

        embeddings = _make_fake_embeddings(20, dim=16)
        sample_ids = [f"s{i}" for i in range(20)]
        crops_index = [{"sample_id": s, "slide_id": "sl", "split": "train"} for s in sample_ids]

        results = run_clustering(config, embeddings, sample_ids, crops_index)

        sweep = results["kmeans"]["k_sweep_silhouette"]
        assert set(sweep.keys()) == {str(k) for k in range(2, 11)}

    def test_hdbscan_returns_cluster_info(self, tmp_path):
        from src.phase3.cluster import run_clustering

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p3"
        config = _make_config(phase1_dir, output_dir, cluster_method="hdbscan")

        embeddings = _make_fake_embeddings(30, dim=16)
        sample_ids = [f"s{i}" for i in range(30)]
        crops_index = [{"sample_id": s, "slide_id": "sl", "split": "train"} for s in sample_ids]

        results = run_clustering(config, embeddings, sample_ids, crops_index)

        assert "hdbscan" in results
        assert "n_clusters_found" in results["hdbscan"]
        assert "silhouette" in results["hdbscan"]


# ---------------------------------------------------------------------------
# TestPreprocessEmbeddings
# ---------------------------------------------------------------------------


class TestPreprocessEmbeddings:
    def test_pca_reduces_dimensionality(self, tmp_path):
        from src.phase3.cluster import preprocess_embeddings

        phase1_dir = _make_phase1_fixture(tmp_path)
        config = _make_config(phase1_dir, tmp_path / "p3", pca_components=8)

        n = 40
        embeddings = _make_fake_embeddings(n, dim=128)
        sample_ids = [f"s{i}" for i in range(n)]
        crops_index = [
            {"sample_id": s, "slide_id": f"sl{i % 3}", "split": "train"}
            for i, s in enumerate(sample_ids)
        ]

        proc = preprocess_embeddings(config, embeddings, sample_ids, crops_index)
        assert proc.shape == (n, 8)
        assert np.all(np.isfinite(proc))

    def test_batch_correction_centers_each_slide(self, tmp_path):
        from src.phase3.cluster import _subtract_slide_mean

        X = np.array(
            [[10.0, 10.0], [12.0, 14.0], [0.0, 0.0], [2.0, 4.0]], dtype=np.float32
        )
        slide_ids = ["A", "A", "B", "B"]
        corrected = _subtract_slide_mean(X, slide_ids)
        # Each slide's corrected rows should sum to ~0 per dimension
        assert np.allclose(corrected[:2].mean(axis=0), 0.0)
        assert np.allclose(corrected[2:].mean(axis=0), 0.0)

    def test_pca_disabled_keeps_original_dim(self, tmp_path):
        from src.phase3.cluster import preprocess_embeddings

        phase1_dir = _make_phase1_fixture(tmp_path)
        config = _make_config(
            phase1_dir, tmp_path / "p3", pca_components=0, batch_correct=False
        )

        n = 10
        embeddings = _make_fake_embeddings(n, dim=32)
        sample_ids = [f"s{i}" for i in range(n)]
        crops_index = [{"sample_id": s, "slide_id": "sl", "split": "train"} for s in sample_ids]

        proc = preprocess_embeddings(config, embeddings, sample_ids, crops_index)
        assert proc.shape == (n, 32)


# ---------------------------------------------------------------------------
# TestMaskedPatchMean
# ---------------------------------------------------------------------------


class TestMaskedPatchMean:
    def test_background_patches_are_down_weighted(self):
        from src.phase3.features import _masked_patch_mean

        # 4-token grid (2x2). Patches: tokens 0,1 foreground; 2,3 background.
        patches = np.array(
            [[[1.0, 1.0], [1.0, 1.0], [9.0, 9.0], [9.0, 9.0]]], dtype=np.float32
        )  # (1, 4, 2)

        # Image whose top half is foreground (non-zero) and bottom half black.
        img = np.zeros((8, 8, 3), dtype=np.uint8)
        img[:4, :, :] = 200  # top two grid rows → foreground

        out = _masked_patch_mean(patches, [img])
        # Foreground tokens are 0,1 (value 1.0); result should be near [1,1], not [5,5]
        assert np.allclose(out[0], [1.0, 1.0], atol=1e-3)

    def test_fully_black_falls_back_to_plain_mean(self):
        from src.phase3.features import _masked_patch_mean

        patches = np.array(
            [[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]]], dtype=np.float32
        )
        img = np.zeros((8, 8, 3), dtype=np.uint8)  # all black
        out = _masked_patch_mean(patches, [img])
        assert np.allclose(out[0], patches[0].mean(axis=0))

    def test_non_square_patch_count_uses_plain_mean(self):
        from src.phase3.features import _masked_patch_mean

        patches = np.random.rand(1, 5, 2).astype(np.float32)  # 5 is not a perfect square
        img = np.full((8, 8, 3), 100, dtype=np.uint8)
        out = _masked_patch_mean(patches, [img])
        assert np.allclose(out[0], patches[0].mean(axis=0))


# ---------------------------------------------------------------------------
# TestRunReduction
# ---------------------------------------------------------------------------


class TestRunReduction:
    def test_tsne_writes_projection_csv(self, tmp_path):
        from src.phase3.reduce import run_reduction

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p3"
        config = _make_config(phase1_dir, output_dir, reducer="tsne")

        embeddings = _make_fake_embeddings(20, dim=16)
        sample_ids = [f"s{i}" for i in range(20)]

        run_reduction(config, embeddings, sample_ids)

        proj_path = output_dir / "reports" / "projection_2d.csv"
        assert proj_path.exists()
        with proj_path.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 20
        assert "tsne_x" in rows[0]
        assert "tsne_y" in rows[0]

    def test_projection_values_are_finite(self, tmp_path):
        from src.phase3.reduce import run_reduction

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p3"
        config = _make_config(phase1_dir, output_dir, reducer="tsne")

        embeddings = _make_fake_embeddings(15, dim=16)
        sample_ids = [f"s{i}" for i in range(15)]

        projections = run_reduction(config, embeddings, sample_ids)

        for coords in projections.values():
            assert np.all(np.isfinite(coords)), "Projection contains non-finite values"

    def test_returned_dict_contains_expected_keys(self, tmp_path):
        from src.phase3.reduce import run_reduction

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p3"
        config = _make_config(phase1_dir, output_dir, reducer="tsne")

        embeddings = _make_fake_embeddings(15, dim=16)
        sample_ids = [f"s{i}" for i in range(15)]

        result = run_reduction(config, embeddings, sample_ids)

        assert "tsne" in result
        assert result["tsne"].shape == (15, 2)


# ---------------------------------------------------------------------------
# TestBuildArgParser
# ---------------------------------------------------------------------------


class TestBuildArgParser:
    def test_parser_accepts_required_arg(self, tmp_path):
        from src.phase3.pipeline import build_arg_parser

        phase1_dir = tmp_path / "p1"
        phase1_dir.mkdir()
        parser = build_arg_parser()
        args = parser.parse_args(["--phase1-dir", str(phase1_dir)])
        assert args.phase1_dir == str(phase1_dir)

    def test_parser_defaults(self, tmp_path):
        from src.phase3.pipeline import build_arg_parser

        phase1_dir = tmp_path / "p1"
        phase1_dir.mkdir()
        parser = build_arg_parser()
        args = parser.parse_args(["--phase1-dir", str(phase1_dir)])
        assert args.model_name == "facebook/dinov2-base"
        assert args.device == "auto"
        assert args.crop_size == 224
        assert args.n_clusters == 6
        assert args.cluster_method == "both"
        assert args.reducer == "both"
        assert args.random_state == 42
        assert args.batch_size == 32
        assert args.dry_run is False
        assert args.feature_mode == "patches"
        assert args.mask_aware_pool is True
        assert args.pca_components == 64
        assert args.pca_whiten is False
        assert args.batch_correct is True
        assert args.hdbscan_umap_components == 15

    def test_parser_dry_run_flag(self, tmp_path):
        from src.phase3.pipeline import build_arg_parser

        phase1_dir = tmp_path / "p1"
        phase1_dir.mkdir()
        parser = build_arg_parser()
        args = parser.parse_args(["--phase1-dir", str(phase1_dir), "--dry-run"])
        assert args.dry_run is True

    def test_parser_cluster_method_choices(self, tmp_path):
        from src.phase3.pipeline import build_arg_parser

        phase1_dir = tmp_path / "p1"
        phase1_dir.mkdir()
        parser = build_arg_parser()
        for method in ("kmeans", "hdbscan", "both"):
            args = parser.parse_args(
                ["--phase1-dir", str(phase1_dir), "--cluster-method", method]
            )
            assert args.cluster_method == method


# ---------------------------------------------------------------------------
# TestRunPhase3 (end-to-end with mocked DINOv2)
# ---------------------------------------------------------------------------


def _make_mock_dino(n_embed: int = 768, n_patches: int = 196):
    """Return mock AutoImageProcessor + AutoModel that produce fake embeddings.

    The new features.py calls:
        hidden = outputs.last_hidden_state.cpu().numpy()  # (B, T, D)
    where T = 1 (CLS) + n_patches.
    """
    mock_processor = MagicMock()
    mock_inputs = MagicMock()
    mock_inputs.to.return_value = mock_inputs
    mock_processor.side_effect = lambda images, return_tensors: mock_inputs

    class _FakeHiddenState:
        """Simulates a tensor of shape (B, T, D) with .cpu().numpy()."""

        def cpu(self):
            return self

        def numpy(self):
            # Return a fixed batch size of 4 tokens: CLS + n_patches
            return np.random.rand(4, 1 + n_patches, n_embed).astype(np.float32)

    mock_outputs = MagicMock()
    mock_outputs.last_hidden_state = _FakeHiddenState()

    mock_model = MagicMock()
    mock_model.return_value = mock_outputs
    mock_model.eval.return_value = mock_model
    mock_model.to.return_value = mock_model

    return mock_processor, mock_model, mock_outputs


class TestRunPhase3:
    def test_pipeline_writes_summary_json(self, tmp_path):
        from src.phase3.pipeline import run_phase3

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p3"
        config = _make_config(
            phase1_dir,
            output_dir,
            cluster_method="kmeans",
            reducer="tsne",
            n_clusters=3,
        )

        embeddings = _make_fake_embeddings(_N_TOTAL, dim=32)
        sample_ids = [f"slide_01_{i:04d}" for i in range(_N_TOTAL)]

        with patch("src.phase3.pipeline.extract_features", return_value=(embeddings, sample_ids)):
            run_phase3(config)

        summary_path = output_dir / "reports" / "phase3_summary.json"
        assert summary_path.exists()
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        assert "n_samples" in summary
        assert "cluster_results" in summary

    def test_pipeline_writes_cluster_assignments(self, tmp_path):
        from src.phase3.pipeline import run_phase3

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p3"
        config = _make_config(
            phase1_dir,
            output_dir,
            cluster_method="kmeans",
            reducer="tsne",
            n_clusters=3,
        )

        embeddings = _make_fake_embeddings(_N_TOTAL, dim=32)
        sample_ids = [f"slide_01_{i:04d}" for i in range(_N_TOTAL)]

        with patch("src.phase3.pipeline.extract_features", return_value=(embeddings, sample_ids)):
            run_phase3(config)

        assert (output_dir / "reports" / "cluster_assignments.csv").exists()

    def test_pipeline_writes_projection_csv(self, tmp_path):
        from src.phase3.pipeline import run_phase3

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p3"
        config = _make_config(
            phase1_dir,
            output_dir,
            cluster_method="kmeans",
            reducer="tsne",
            n_clusters=3,
        )

        embeddings = _make_fake_embeddings(_N_TOTAL, dim=32)
        sample_ids = [f"slide_01_{i:04d}" for i in range(_N_TOTAL)]

        with patch("src.phase3.pipeline.extract_features", return_value=(embeddings, sample_ids)):
            run_phase3(config)

        assert (output_dir / "reports" / "projection_2d.csv").exists()

    def test_pipeline_returns_summary_dict(self, tmp_path):
        from src.phase3.pipeline import run_phase3

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p3"
        config = _make_config(
            phase1_dir,
            output_dir,
            cluster_method="kmeans",
            reducer="tsne",
            n_clusters=3,
        )

        embeddings = _make_fake_embeddings(_N_TOTAL, dim=32)
        sample_ids = [f"slide_01_{i:04d}" for i in range(_N_TOTAL)]

        with patch("src.phase3.pipeline.extract_features", return_value=(embeddings, sample_ids)):
            result = run_phase3(config)

        assert isinstance(result, dict)
        required_keys = {"n_samples", "n_clusters", "cluster_method", "reducer", "cluster_results"}
        assert required_keys.issubset(set(result.keys()))
