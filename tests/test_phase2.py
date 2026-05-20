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
# Optional export — TestDiceIou is skipped if not present
# ---------------------------------------------------------------------------
try:
    from src.phase2.evaluate import compute_dice_iou as _compute_dice_iou

    _HAS_COMPUTE_DICE_IOU = True
except (ImportError, AttributeError):
    _HAS_COMPUTE_DICE_IOU = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_IMGSZ = 640
_N_TRAIN = 4
_N_VAL = 2

# ---------------------------------------------------------------------------
# Synthetic fixture builders
# ---------------------------------------------------------------------------


def _make_central_mask(imgsz: int = _IMGSZ) -> np.ndarray:
    mask = np.zeros((imgsz, imgsz), dtype=np.uint8)
    q = imgsz // 4
    mask[q : imgsz - q, q : imgsz - q] = 255
    return mask


def _make_phase1_fixture(
    tmp_path: Path,
    n_train: int = _N_TRAIN,
    n_val: int = _N_VAL,
) -> Path:
    """Create a minimal but complete Phase 1 artifact tree under tmp_path/phase1/."""
    phase1_dir = tmp_path / "phase1"
    yolo_dir = phase1_dir / "yolo_dataset"

    for split in ("train", "val"):
        (yolo_dir / "images" / split).mkdir(parents=True)
        (yolo_dir / "labels" / split).mkdir(parents=True)

    masks_dir = phase1_dir / "masks"
    masks_dir.mkdir(parents=True)
    reports_dir = phase1_dir / "reports"
    reports_dir.mkdir(parents=True)

    # Sequential indices so sample_ids are unique across splits
    samples: list[tuple[str, int]] = []
    for i in range(n_train):
        samples.append(("train", i))
    for i in range(n_val):
        samples.append(("val", n_train + i))

    rows: list[dict[str, str]] = []
    for split, idx in samples:
        sample_id = f"slide_01_{idx:04d}"

        color = (idx * 30) % 200 + 30
        image = np.full((_IMGSZ, _IMGSZ, 3), color, dtype=np.uint8)
        cv2.imwrite(str(yolo_dir / "images" / split / f"{sample_id}.png"), image)

        mask = _make_central_mask(_IMGSZ)
        cv2.imwrite(str(masks_dir / f"{sample_id}.png"), mask)

        label_path = yolo_dir / "labels" / split / f"{sample_id}.txt"
        label_path.write_text(
            "0 0.3 0.3 0.7 0.3 0.7 0.7 0.3 0.7\n", encoding="utf-8"
        )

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

    data_yaml = yolo_dir / "data.yaml"
    data_yaml.write_text(
        f"path: {yolo_dir.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names: ['glomerulus']\n",
        encoding="utf-8",
    )

    metadata_csv = reports_dir / "phase1_metadata.csv"
    fieldnames = ["sample_id", "slide_id", "split", "image_path", "label_path", "mask_path"]
    with metadata_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return phase1_dir


def _make_mock_yolo_instance(output_dir: Path) -> tuple[MagicMock, Path, Path]:
    """
    Create dummy weight files and a fully configured mock YOLO instance.

    Returns (mock_instance, best_pt_path, run_dir).
    """
    run_dir = output_dir / "yolo_run" / "train"
    (run_dir / "weights").mkdir(parents=True, exist_ok=True)
    best_pt = run_dir / "weights" / "best.pt"
    best_pt.write_bytes(b"fake")
    (run_dir / "weights" / "last.pt").write_bytes(b"fake")

    # Fake tensor: central square filled
    arr = np.zeros((_IMGSZ, _IMGSZ), dtype=np.float32)
    q = _IMGSZ // 4
    arr[q : _IMGSZ - q, q : _IMGSZ - q] = 1.0

    mock_tensor = MagicMock()
    mock_tensor.cpu.return_value.numpy.return_value = arr

    mock_masks = MagicMock()
    mock_masks.data = [mock_tensor]
    mock_masks.xy = [
        np.array([[192, 192], [448, 192], [448, 448], [192, 448]], dtype=np.float32)
    ]
    mock_masks.__len__ = MagicMock(return_value=1)

    mock_result = MagicMock()
    mock_result.masks = mock_masks
    mock_result.orig_shape = (_IMGSZ, _IMGSZ)

    mock_metrics = MagicMock()
    mock_metrics.box.map50 = 0.72
    mock_metrics.box.map = 0.48
    mock_metrics.seg.map50 = 0.68
    mock_metrics.seg.map = 0.45

    mock_yolo = MagicMock()
    mock_yolo.train.return_value = MagicMock(save_dir=str(run_dir))
    mock_yolo.val.return_value = mock_metrics
    mock_yolo.predict.return_value = [mock_result]

    return mock_yolo, best_pt, run_dir


def _make_config(phase1_dir: Path, output_dir: Path, **kwargs):
    from src.phase2.config import Phase2Config

    return Phase2Config(
        phase1_dir=phase1_dir,
        output_dir=output_dir,
        device="cpu",
        **kwargs,
    )


def _write_perfect_pred_masks(phase1_dir: Path, output_dir: Path) -> Path:
    """Copy GT masks as prediction masks (perfect overlap)."""
    pred_dir = output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    metadata_csv = phase1_dir / "reports" / "phase1_metadata.csv"
    with metadata_csv.open(encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == "val"]

    for row in rows:
        sample_id = row["sample_id"]
        gt_path = phase1_dir / row["mask_path"]
        img = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(str(pred_dir / f"{sample_id}_pred_mask.png"), img)

    return pred_dir


def _write_blank_pred_masks(phase1_dir: Path, output_dir: Path) -> Path:
    """Write all-zero prediction masks."""
    pred_dir = output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    metadata_csv = phase1_dir / "reports" / "phase1_metadata.csv"
    with metadata_csv.open(encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == "val"]

    blank = np.zeros((_IMGSZ, _IMGSZ), dtype=np.uint8)
    for row in rows:
        cv2.imwrite(str(pred_dir / f"{row['sample_id']}_pred_mask.png"), blank)

    return pred_dir


# ---------------------------------------------------------------------------
# TestPhase2Config
# ---------------------------------------------------------------------------


class TestPhase2Config:
    def test_defaults_are_set(self, tmp_path):
        from src.phase2.config import Phase2Config

        phase1_dir = tmp_path / "p1"
        phase1_dir.mkdir()
        config = Phase2Config(phase1_dir=phase1_dir, output_dir=tmp_path / "p2")
        assert config.model_size == "m"
        assert config.epochs == 50
        assert config.batch == 16
        assert config.imgsz == 640
        assert config.device == "0"
        assert config.disable_mosaic is False
        assert config.dry_run is False

    def test_validate_passes_for_valid_config(self, tmp_path):
        from src.phase2.config import Phase2Config

        phase1_dir = tmp_path / "p1"
        phase1_dir.mkdir()
        config = Phase2Config(phase1_dir=phase1_dir, output_dir=tmp_path / "p2")
        config.validate()

    def test_validate_raises_if_phase1_dir_missing(self, tmp_path):
        from src.phase2.config import Phase2Config

        config = Phase2Config(
            phase1_dir=tmp_path / "no_such_dir",
            output_dir=tmp_path / "p2",
        )
        with pytest.raises(ValueError, match="phase1_dir"):
            config.validate()

    @pytest.mark.parametrize("size", ["n", "s", "m", "l", "x"])
    def test_validate_accepts_all_model_sizes(self, tmp_path, size):
        from src.phase2.config import Phase2Config

        phase1_dir = tmp_path / "p1"
        phase1_dir.mkdir()
        config = Phase2Config(
            phase1_dir=phase1_dir, output_dir=tmp_path / "p2", model_size=size
        )
        config.validate()

    def test_validate_rejects_unknown_model_size(self, tmp_path):
        from src.phase2.config import Phase2Config

        phase1_dir = tmp_path / "p1"
        phase1_dir.mkdir()
        config = Phase2Config(
            phase1_dir=phase1_dir, output_dir=tmp_path / "p2", model_size="z"
        )
        with pytest.raises(ValueError, match="model_size"):
            config.validate()

    @pytest.mark.parametrize("epochs", [0, -1])
    def test_validate_rejects_non_positive_epochs(self, tmp_path, epochs):
        from src.phase2.config import Phase2Config

        phase1_dir = tmp_path / "p1"
        phase1_dir.mkdir()
        config = Phase2Config(
            phase1_dir=phase1_dir, output_dir=tmp_path / "p2", epochs=epochs
        )
        with pytest.raises(ValueError, match="epochs"):
            config.validate()

    @pytest.mark.parametrize("batch", [0, -4])
    def test_validate_rejects_non_positive_batch(self, tmp_path, batch):
        from src.phase2.config import Phase2Config

        phase1_dir = tmp_path / "p1"
        phase1_dir.mkdir()
        config = Phase2Config(
            phase1_dir=phase1_dir, output_dir=tmp_path / "p2", batch=batch
        )
        with pytest.raises(ValueError, match="batch"):
            config.validate()

    def test_from_namespace_round_trips(self, tmp_path):
        from src.phase2.config import Phase2Config

        phase1_dir = tmp_path / "p1"
        phase1_dir.mkdir()
        ns = argparse.Namespace(
            phase1_dir=str(phase1_dir),
            output_dir=str(tmp_path / "p2"),
            model_size="s",
            epochs=10,
            batch=8,
            imgsz=320,
            device="cpu",
            disable_mosaic=True,
            dry_run=True,
        )
        config = Phase2Config.from_namespace(ns)
        assert config.phase1_dir == phase1_dir
        assert config.output_dir == tmp_path / "p2"
        assert config.model_size == "s"
        assert config.epochs == 10
        assert config.batch == 8
        assert config.imgsz == 320
        assert config.device == "cpu"
        assert config.disable_mosaic is True
        assert config.dry_run is True


# ---------------------------------------------------------------------------
# TestRunTraining
# ---------------------------------------------------------------------------


class TestRunTraining:
    def test_returns_best_pt_and_run_dir(self, tmp_path):
        from src.phase2.train import run_training

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p2"
        config = _make_config(phase1_dir, output_dir)
        mock_yolo, _best_pt, _run_dir = _make_mock_yolo_instance(output_dir)

        with patch("ultralytics.YOLO", create=True, return_value=mock_yolo):
            result_best, result_run = run_training(config)

        assert str(result_best).endswith("best.pt")
        assert result_run.is_dir()

    def test_dry_run_overrides_epochs_to_1(self, tmp_path):
        from src.phase2.train import run_training

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p2"
        config = _make_config(phase1_dir, output_dir, dry_run=True, epochs=30)
        mock_yolo, _, _ = _make_mock_yolo_instance(output_dir)

        with patch("ultralytics.YOLO", create=True, return_value=mock_yolo):
            run_training(config)

        assert mock_yolo.train.call_args.kwargs["epochs"] == 1

    def test_disable_mosaic_passes_mosaic_zero(self, tmp_path):
        from src.phase2.train import run_training

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p2"
        config = _make_config(phase1_dir, output_dir, disable_mosaic=True)
        mock_yolo, _, _ = _make_mock_yolo_instance(output_dir)

        with patch("ultralytics.YOLO", create=True, return_value=mock_yolo):
            run_training(config)

        assert mock_yolo.train.call_args.kwargs.get("mosaic") == pytest.approx(0.0)

    def test_mosaic_not_forced_when_not_disabled(self, tmp_path):
        from src.phase2.train import run_training

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p2"
        config = _make_config(phase1_dir, output_dir, disable_mosaic=False)
        mock_yolo, _, _ = _make_mock_yolo_instance(output_dir)

        with patch("ultralytics.YOLO", create=True, return_value=mock_yolo):
            run_training(config)

        # mosaic key must be absent (or not equal to 0.0)
        assert mock_yolo.train.call_args.kwargs.get("mosaic") != 0.0

    def test_model_name_matches_size(self, tmp_path):
        from src.phase2.train import run_training

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p2"
        config = _make_config(phase1_dir, output_dir, model_size="s")
        mock_yolo, _, _ = _make_mock_yolo_instance(output_dir)

        with patch("ultralytics.YOLO", create=True, return_value=mock_yolo) as mock_cls:
            run_training(config)

        yolo_arg = mock_cls.call_args.args[0]
        assert "yolov8s-seg" in yolo_arg


# ---------------------------------------------------------------------------
# TestRunPredictions
# ---------------------------------------------------------------------------


class TestRunPredictions:
    def test_writes_pred_masks_for_val_samples(self, tmp_path):
        from src.phase2.predict import run_predictions

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p2"
        output_dir.mkdir()
        weights_path = tmp_path / "best.pt"
        weights_path.write_bytes(b"fake")
        config = _make_config(phase1_dir, output_dir)
        mock_yolo, _, _ = _make_mock_yolo_instance(tmp_path / "junk")

        with patch("ultralytics.YOLO", create=True, return_value=mock_yolo):
            pred_dir = run_predictions(config, weights_path)

        masks = list(pred_dir.glob("*_pred_mask.png"))
        assert len(masks) == _N_VAL

    def test_pred_masks_are_binary_uint8(self, tmp_path):
        from src.phase2.predict import run_predictions

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p2"
        output_dir.mkdir()
        weights_path = tmp_path / "best.pt"
        weights_path.write_bytes(b"fake")
        config = _make_config(phase1_dir, output_dir)
        mock_yolo, _, _ = _make_mock_yolo_instance(tmp_path / "junk")

        with patch("ultralytics.YOLO", create=True, return_value=mock_yolo):
            pred_dir = run_predictions(config, weights_path)

        for mask_path in pred_dir.glob("*_pred_mask.png"):
            img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            assert img is not None
            unique = set(img.flatten().tolist())
            assert unique.issubset({0, 255})

    def test_blank_mask_written_when_no_prediction(self, tmp_path):
        from src.phase2.predict import run_predictions

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p2"
        output_dir.mkdir()
        weights_path = tmp_path / "best.pt"
        weights_path.write_bytes(b"fake")
        config = _make_config(phase1_dir, output_dir)

        mock_result = MagicMock()
        mock_result.masks = None
        mock_yolo = MagicMock()
        mock_yolo.predict.return_value = [mock_result]

        with patch("ultralytics.YOLO", create=True, return_value=mock_yolo):
            pred_dir = run_predictions(config, weights_path)

        for mask_path in pred_dir.glob("*_pred_mask.png"):
            img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            assert img is not None
            assert int(img.max()) == 0

    def test_only_val_samples_are_predicted(self, tmp_path):
        from src.phase2.predict import run_predictions

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p2"
        output_dir.mkdir()
        weights_path = tmp_path / "best.pt"
        weights_path.write_bytes(b"fake")
        config = _make_config(phase1_dir, output_dir)
        mock_yolo, _, _ = _make_mock_yolo_instance(tmp_path / "junk")

        with patch("ultralytics.YOLO", create=True, return_value=mock_yolo):
            run_predictions(config, weights_path)

        assert mock_yolo.predict.call_count == _N_VAL


# ---------------------------------------------------------------------------
# TestRunEvaluation
# ---------------------------------------------------------------------------


class TestRunEvaluation:
    def test_summary_json_is_written(self, tmp_path):
        from src.phase2.evaluate import run_evaluation

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p2"
        weights_path = tmp_path / "best.pt"
        weights_path.write_bytes(b"fake")
        pred_dir = _write_perfect_pred_masks(phase1_dir, output_dir)
        config = _make_config(phase1_dir, output_dir)
        mock_yolo, _, _ = _make_mock_yolo_instance(tmp_path / "junk")

        with patch("ultralytics.YOLO", create=True, return_value=mock_yolo):
            run_evaluation(config, weights_path, pred_dir)

        assert (output_dir / "reports" / "phase2_summary.json").exists()

    def test_metadata_csv_is_written_with_correct_columns(self, tmp_path):
        from src.phase2.evaluate import run_evaluation

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p2"
        weights_path = tmp_path / "best.pt"
        weights_path.write_bytes(b"fake")
        pred_dir = _write_perfect_pred_masks(phase1_dir, output_dir)
        config = _make_config(phase1_dir, output_dir)
        mock_yolo, _, _ = _make_mock_yolo_instance(tmp_path / "junk")

        with patch("ultralytics.YOLO", create=True, return_value=mock_yolo):
            run_evaluation(config, weights_path, pred_dir)

        csv_path = output_dir / "reports" / "phase2_metadata.csv"
        assert csv_path.exists()
        with csv_path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
            fieldnames = set(reader.fieldnames or [])

        expected_cols = {"sample_id", "slide_id", "split", "dice", "iou", "pred_mask_path"}
        assert expected_cols.issubset(fieldnames)
        assert len(rows) == _N_VAL

    def test_summary_contains_required_keys(self, tmp_path):
        from src.phase2.evaluate import run_evaluation

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p2"
        weights_path = tmp_path / "best.pt"
        weights_path.write_bytes(b"fake")
        pred_dir = _write_perfect_pred_masks(phase1_dir, output_dir)
        config = _make_config(phase1_dir, output_dir)
        mock_yolo, _, _ = _make_mock_yolo_instance(tmp_path / "junk")

        with patch("ultralytics.YOLO", create=True, return_value=mock_yolo):
            summary = run_evaluation(config, weights_path, pred_dir)

        required = {
            "map50_box",
            "map50_95_box",
            "map50_mask",
            "map50_95_mask",
            "mean_dice",
            "mean_iou",
            "std_dice",
            "std_iou",
            "num_val_samples",
            "model_size",
            "epochs",
            "best_weights",
        }
        assert required.issubset(set(summary.keys()))

    def test_dice_and_iou_are_in_valid_range(self, tmp_path):
        from src.phase2.evaluate import run_evaluation

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p2"
        weights_path = tmp_path / "best.pt"
        weights_path.write_bytes(b"fake")
        pred_dir = _write_perfect_pred_masks(phase1_dir, output_dir)
        config = _make_config(phase1_dir, output_dir)
        mock_yolo, _, _ = _make_mock_yolo_instance(tmp_path / "junk")

        with patch("ultralytics.YOLO", create=True, return_value=mock_yolo):
            summary = run_evaluation(config, weights_path, pred_dir)

        assert 0.0 <= summary["mean_dice"] <= 1.0
        assert 0.0 <= summary["mean_iou"] <= 1.0

    def test_perfect_prediction_gives_dice_1(self, tmp_path):
        from src.phase2.evaluate import run_evaluation

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p2"
        weights_path = tmp_path / "best.pt"
        weights_path.write_bytes(b"fake")
        pred_dir = _write_perfect_pred_masks(phase1_dir, output_dir)
        config = _make_config(phase1_dir, output_dir)
        mock_yolo, _, _ = _make_mock_yolo_instance(tmp_path / "junk")

        with patch("ultralytics.YOLO", create=True, return_value=mock_yolo):
            summary = run_evaluation(config, weights_path, pred_dir)

        assert summary["mean_dice"] == pytest.approx(1.0, abs=1e-4)
        assert summary["mean_iou"] == pytest.approx(1.0, abs=1e-4)

    def test_blank_prediction_gives_dice_0(self, tmp_path):
        from src.phase2.evaluate import run_evaluation

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p2"
        weights_path = tmp_path / "best.pt"
        weights_path.write_bytes(b"fake")
        pred_dir = _write_blank_pred_masks(phase1_dir, output_dir)
        config = _make_config(phase1_dir, output_dir)
        mock_yolo, _, _ = _make_mock_yolo_instance(tmp_path / "junk")

        with patch("ultralytics.YOLO", create=True, return_value=mock_yolo):
            summary = run_evaluation(config, weights_path, pred_dir)

        assert summary["mean_dice"] == pytest.approx(0.0, abs=1e-4)


# ---------------------------------------------------------------------------
# TestRunPhase2
# ---------------------------------------------------------------------------


class TestRunPhase2:
    def test_full_pipeline_writes_all_outputs(self, tmp_path):
        from src.phase2.pipeline import run_phase2

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p2"
        config = _make_config(phase1_dir, output_dir)
        mock_yolo, _, _ = _make_mock_yolo_instance(output_dir)

        with patch("ultralytics.YOLO", create=True, return_value=mock_yolo):
            run_phase2(config)

        assert (output_dir / "reports" / "phase2_summary.json").exists()
        assert (output_dir / "reports" / "phase2_metadata.csv").exists()
        assert any((output_dir / "predictions").glob("*_pred_mask.png"))

    def test_full_pipeline_returns_summary_dict(self, tmp_path):
        from src.phase2.pipeline import run_phase2

        phase1_dir = _make_phase1_fixture(tmp_path)
        output_dir = tmp_path / "p2"
        config = _make_config(phase1_dir, output_dir)
        mock_yolo, _, _ = _make_mock_yolo_instance(output_dir)

        with patch("ultralytics.YOLO", create=True, return_value=mock_yolo):
            result = run_phase2(config)

        assert isinstance(result, dict)
        assert "mean_dice" in result


# ---------------------------------------------------------------------------
# TestBuildArgParser
# ---------------------------------------------------------------------------


class TestBuildArgParser:
    def test_parser_accepts_required_args(self, tmp_path):
        from src.phase2.pipeline import build_arg_parser

        phase1_dir = tmp_path / "p1"
        phase1_dir.mkdir()
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--phase1-dir", str(phase1_dir),
                "--output-dir", str(tmp_path / "p2"),
                "--model-size", "s",
                "--epochs", "10",
                "--batch", "8",
                "--device", "cpu",
            ]
        )
        assert args.phase1_dir == str(phase1_dir)
        assert args.model_size == "s"
        assert args.epochs == 10
        assert args.batch == 8
        assert args.device == "cpu"

    def test_parser_has_dry_run_flag(self, tmp_path):
        from src.phase2.pipeline import build_arg_parser

        phase1_dir = tmp_path / "p1"
        phase1_dir.mkdir()
        parser = build_arg_parser()
        args = parser.parse_args(["--phase1-dir", str(phase1_dir), "--dry-run"])
        assert args.dry_run is True

    def test_parser_has_disable_mosaic_flag(self, tmp_path):
        from src.phase2.pipeline import build_arg_parser

        phase1_dir = tmp_path / "p1"
        phase1_dir.mkdir()
        parser = build_arg_parser()
        args = parser.parse_args(["--phase1-dir", str(phase1_dir), "--disable-mosaic"])
        assert args.disable_mosaic is True

    def test_parser_defaults(self, tmp_path):
        from src.phase2.pipeline import build_arg_parser

        phase1_dir = tmp_path / "p1"
        phase1_dir.mkdir()
        parser = build_arg_parser()
        args = parser.parse_args(["--phase1-dir", str(phase1_dir)])
        assert args.epochs == 50
        assert args.batch == 16
        assert args.imgsz == 640
        assert args.model_size == "m"
        assert args.dry_run is False
        assert args.disable_mosaic is False


# ---------------------------------------------------------------------------
# TestDiceIou  (skipped when compute_dice_iou is not exported)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _HAS_COMPUTE_DICE_IOU,
    reason="compute_dice_iou not exported from src.phase2.evaluate",
)
class TestDiceIou:
    def test_identical_masks_give_1(self):
        mask = np.zeros((_IMGSZ, _IMGSZ), dtype=np.uint8)
        mask[100:400, 100:400] = 1
        dice, iou = _compute_dice_iou(mask, mask)
        assert dice == pytest.approx(1.0)
        assert iou == pytest.approx(1.0)

    def test_disjoint_masks_give_0(self):
        pred = np.zeros((_IMGSZ, _IMGSZ), dtype=np.uint8)
        pred[0:100, 0:100] = 1
        gt = np.zeros((_IMGSZ, _IMGSZ), dtype=np.uint8)
        gt[500:640, 500:640] = 1
        dice, iou = _compute_dice_iou(pred, gt)
        assert dice == pytest.approx(0.0)
        assert iou == pytest.approx(0.0)

    def test_blank_pred_gives_0(self):
        pred = np.zeros((_IMGSZ, _IMGSZ), dtype=np.uint8)
        gt = np.zeros((_IMGSZ, _IMGSZ), dtype=np.uint8)
        gt[100:400, 100:400] = 1
        dice, iou = _compute_dice_iou(pred, gt)
        assert dice == pytest.approx(0.0)
        assert iou == pytest.approx(0.0)

    def test_50_percent_overlap(self):
        # 3 equal regions; pred covers [0,1], gt covers [1,2]
        # intersection=1, union=3 -> iou=1/3=25/75; dice=2/4=50/100
        pred = np.array([1, 1, 0], dtype=np.uint8)
        gt = np.array([0, 1, 1], dtype=np.uint8)
        dice, iou = _compute_dice_iou(pred, gt)
        assert iou == pytest.approx(25 / 75, abs=1e-4)
        assert dice == pytest.approx(50 / 100, abs=1e-4)


