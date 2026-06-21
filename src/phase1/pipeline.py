from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import random
from collections import Counter
from pathlib import Path

import cv2

from .annotations import (
    Annotation,
    build_annotation_index_rows,
    discover_slide_pairs,
    parse_asap_xml,
)
from .config import Phase1Config
from .normalize import (
    MacenkoStainNormalizer,
    StainNormalizationError,
    is_mostly_background,
    load_rgb_image,
)
from .wsi import OpenSlideReader, SlideReadError, extract_patch_from_annotation, extract_background_patch
from .yolo import split_slide_ids, write_data_yaml, write_yolo_polygon_label

LOGGER = logging.getLogger("phase1")


def run_phase1(config: Phase1Config) -> dict[str, object]:
    config.validate()
    output_paths = _prepare_output_paths(config)

    pairs, warnings = discover_slide_pairs(config.input_dir)
    for warning in warnings:
        LOGGER.warning(warning)
    if not pairs:
        raise RuntimeError(f"No matched .svs/.xml pairs found in {config.input_dir}")

    annotations_by_slide: dict[str, list[Annotation]] = {}
    annotation_type_counter: Counter[str] = Counter()
    all_annotations: list[Annotation] = []

    for pair in pairs:
        annotations = parse_asap_xml(
            xml_path=pair.xml_path,
            slide_id=pair.slide_id,
            spline_points=config.spline_points,
        )
        annotations_by_slide[pair.slide_id] = annotations
        all_annotations.extend(annotations)
        annotation_type_counter.update(annotation.annotation_type for annotation in annotations)

    _write_csv(
        rows=build_annotation_index_rows(all_annotations),
        output_path=output_paths["annotation_index_csv"],
    )

    train_slides, val_slides = split_slide_ids(
        slide_ids=[pair.slide_id for pair in pairs],
        train_split=config.train_split,
        random_seed=config.random_seed,
    )

    split_payload = {
        "train_slides": sorted(train_slides),
        "val_slides": sorted(val_slides),
    }
    output_paths["split_json"].write_text(json.dumps(split_payload, indent=2), encoding="utf-8")

    normalizer: MacenkoStainNormalizer | None = None
    normalization_backend = "disabled"
    if config.normalize_stain:
        normalizer = MacenkoStainNormalizer()
        normalization_backend = normalizer.backend_name
        if config.reference_image is not None:
            reference = load_rgb_image(config.reference_image)
            normalizer.fit(reference)
            LOGGER.info("Macenko normalizer fitted from reference image %s", config.reference_image)

    metadata_rows: list[dict[str, object]] = []
    skipped_counter: Counter[str] = Counter()
    total_written = 0
    stop_early = False

    for pair in pairs:
        annotations = annotations_by_slide.get(pair.slide_id, [])
        if not annotations:
            LOGGER.warning("No valid annotations found in %s", pair.xml_path)
            continue

        split = "train" if pair.slide_id in train_slides else "val"
        LOGGER.info("Processing %s (%d annotations) -> %s", pair.slide_id, len(annotations), split)

        try:
            reader_ctx = OpenSlideReader(pair.svs_path)
        except SlideReadError as exc:
            LOGGER.error("Skipping slide %s due to read error: %s", pair.svs_path, exc)
            skipped_counter["slide_read_error"] += len(annotations)
            continue

        with reader_ctx as reader:
            for ann_idx, annotation in enumerate(annotations):
                if config.dry_run_limit is not None and total_written >= config.dry_run_limit:
                    stop_early = True
                    break

                seed_str = f"{pair.slide_id}_{ann_idx}_{config.random_seed}"
                patch_seed = int(hashlib.md5(seed_str.encode()).hexdigest(), 16) % 1000000

                sample = extract_patch_from_annotation(
                    reader=reader,
                    annotation=annotation,
                    tile_size=config.tile_size,
                    padding_ratio=config.padding_ratio,
                    min_mask_area_px=config.min_mask_area_px,
                    jitter_ratio=config.jitter_ratio,
                    seed=patch_seed,
                )
                if sample is None:
                    skipped_counter["invalid_patch"] += 1
                    continue

                sample_id = f"{pair.slide_id}_{ann_idx:04d}"
                raw_image = sample.image
                final_image = raw_image
                normalized = False
                normalization_status = "disabled"

                if normalizer is not None:
                    normalization_status = "ok"
                    if not normalizer.is_fitted:
                        if is_mostly_background(raw_image):
                            normalization_status = "fit_skipped_background"
                        else:
                            normalizer.fit(raw_image)
                            normalization_status = "fitted_from_first_patch"

                    if normalizer.is_fitted:
                        try:
                            final_image = normalizer.transform(raw_image)
                            normalized = True
                            if normalization_status != "fitted_from_first_patch":
                                normalization_status = "ok"
                        except Exception as exc:  # depends on tissue edge cases
                            normalization_status = f"transform_failed:{exc.__class__.__name__}"
                            final_image = raw_image

                image_path = _split_image_path(output_paths, split, sample_id)
                label_path = _split_label_path(output_paths, split, sample_id)
                mask_path = output_paths["masks_dir"] / f"{sample_id}.png"

                _save_rgb_png(image_path, final_image)
                _save_mask_png(mask_path, sample.mask)
                write_yolo_polygon_label(
                    label_path=label_path,
                    class_id=config.class_id,
                    polygon_norm=sample.polygon_norm,
                )

                raw_path = ""
                if config.keep_raw_patches:
                    raw_patch_path = output_paths["raw_patches_dir"] / f"{sample_id}.png"
                    _save_rgb_png(raw_patch_path, raw_image)
                    raw_path = str(raw_patch_path)

                metadata_rows.append(
                    {
                        "sample_id": sample_id,
                        "slide_id": pair.slide_id,
                        "annotation_name": annotation.annotation_name,
                        "annotation_type": annotation.annotation_type,
                        "split": split,
                        "normalized": int(normalized),
                        "normalization_status": normalization_status,
                        "image_path": str(image_path.relative_to(config.output_dir)),
                        "label_path": str(label_path.relative_to(config.output_dir)),
                        "mask_path": str(mask_path.relative_to(config.output_dir)),
                        "raw_patch_path": str(Path(raw_path).relative_to(config.output_dir)) if raw_path else "",
                        "mask_area_px": sample.mask_area_px,
                        "polygon_vertices": int(sample.polygon_norm.shape[0]),
                        "crop_x0": sample.crop_bbox_l0[0],
                        "crop_y0": sample.crop_bbox_l0[1],
                        "crop_x1": sample.crop_bbox_l0[2],
                        "crop_y1": sample.crop_bbox_l0[3],
                        "bbox_xmin": sample.source_bbox_l0[0],
                        "bbox_ymin": sample.source_bbox_l0[1],
                        "bbox_xmax": sample.source_bbox_l0[2],
                        "bbox_ymax": sample.source_bbox_l0[3],
                    }
                )
                total_written += 1

            # Generate background patches for this slide
            num_bg = int(round(len(annotations) * config.bg_ratio))
            if num_bg > 0 and not stop_early:
                # 1. Determine all candidate coordinates on a grid
                step = config.tile_size * 2
                candidates = []
                for cx in range(0, reader.width - config.tile_size + 1, step):
                    for cy in range(0, reader.height - config.tile_size + 1, step):
                        candidates.append((cx, cy))

                # 2. Shuffle candidates deterministically
                seed_offset = int(hashlib.md5(pair.slide_id.encode()).hexdigest(), 16) % 1000000
                rng = random.Random(config.random_seed + seed_offset)
                rng.shuffle(candidates)

                # 3. Get positive bounding boxes on this slide to avoid overlapping
                positive_boxes = [ann.bbox for ann in annotations]

                # Helper: check for overlap
                def overlaps_any(bx, by, size, pos_boxes):
                    tx0, ty0, tx1, ty1 = bx, by, bx + size, by + size
                    for ax0, ay0, ax1, ay1 in pos_boxes:
                        if not (tx1 <= ax0 or tx0 >= ax1 or ty1 <= ay0 or ty0 >= ay1):
                            return True
                    return False

                bg_count = 0
                for cx, cy in candidates:
                    if config.dry_run_limit is not None and total_written >= config.dry_run_limit:
                        stop_early = True
                        break
                    if bg_count >= num_bg:
                        break

                    if overlaps_any(cx, cy, config.tile_size, positive_boxes):
                        continue

                    # Extract background patch and check if it's mostly background
                    try:
                        sample = extract_background_patch(
                            reader=reader,
                            x=cx,
                            y=cy,
                            tile_size=config.tile_size,
                        )
                    except Exception as exc:
                        LOGGER.warning("Could not read background region at (%d, %d): %s", cx, cy, exc)
                        continue

                    raw_image = sample.image
                    if is_mostly_background(raw_image):
                        continue

                    sample_id = f"{pair.slide_id}_bg_{bg_count:04d}"
                    final_image = sample.image
                    normalized = False
                    normalization_status = "disabled"

                    if normalizer is not None:
                        normalization_status = "ok"
                        if not normalizer.is_fitted:
                            normalizer.fit(raw_image)
                            normalization_status = "fitted_from_first_patch"

                        if normalizer.is_fitted:
                            try:
                                final_image = normalizer.transform(raw_image)
                                normalized = True
                                if normalization_status != "fitted_from_first_patch":
                                    normalization_status = "ok"
                            except Exception as exc:
                                normalization_status = f"transform_failed:{exc.__class__.__name__}"
                                final_image = raw_image

                    image_path = _split_image_path(output_paths, split, sample_id)
                    label_path = _split_label_path(output_paths, split, sample_id)
                    mask_path = output_paths["masks_dir"] / f"{sample_id}.png"

                    _save_rgb_png(image_path, final_image)
                    _save_mask_png(mask_path, sample.mask)

                    # write empty label file for background patch
                    label_path.write_text("", encoding="utf-8")

                    raw_path = ""
                    if config.keep_raw_patches:
                        raw_patch_path = output_paths["raw_patches_dir"] / f"{sample_id}.png"
                        _save_rgb_png(raw_patch_path, raw_image)
                        raw_path = str(raw_patch_path)

                    metadata_rows.append(
                        {
                            "sample_id": sample_id,
                            "slide_id": pair.slide_id,
                            "annotation_name": "background",
                            "annotation_type": "background",
                            "split": split,
                            "normalized": int(normalized),
                            "normalization_status": normalization_status,
                            "image_path": str(image_path.relative_to(config.output_dir)),
                            "label_path": str(label_path.relative_to(config.output_dir)),
                            "mask_path": str(mask_path.relative_to(config.output_dir)),
                            "raw_patch_path": str(Path(raw_path).relative_to(config.output_dir)) if raw_path else "",
                            "mask_area_px": 0,
                            "polygon_vertices": 0,
                            "crop_x0": cx,
                            "crop_y0": cy,
                            "crop_x1": cx + config.tile_size,
                            "crop_y1": cy + config.tile_size,
                            "bbox_xmin": 0,
                            "bbox_ymin": 0,
                            "bbox_xmax": 0,
                            "bbox_ymax": 0,
                        }
                    )
                    total_written += 1
                    bg_count += 1

        if stop_early:
            break

    _write_csv(rows=metadata_rows, output_path=output_paths["metadata_csv"])
    data_yaml = write_data_yaml(output_paths["dataset_root"], class_name=config.class_name)

    train_count = sum(1 for row in metadata_rows if row["split"] == "train")
    val_count = sum(1 for row in metadata_rows if row["split"] == "val")

    summary = {
        "input_dir": str(config.input_dir),
        "output_dir": str(config.output_dir),
        "slides_discovered": len(pairs),
        "slides_train": sorted(train_slides),
        "slides_val": sorted(val_slides),
        "annotations_total": len(all_annotations),
        "annotation_type_counts": dict(annotation_type_counter),
        "samples_written": total_written,
        "samples_train": train_count,
        "samples_val": val_count,
        "samples_skipped": dict(skipped_counter),
        "normalize_stain": config.normalize_stain,
        "normalization_backend": normalization_backend,
        "data_yaml": str(data_yaml),
        "dry_run_limit": config.dry_run_limit,
    }
    output_paths["summary_json"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 1: WSI pre-processing pipeline")
    parser.add_argument("--input-dir", required=True, help="Directory with .svs/.xml pairs")
    parser.add_argument(
        "--output-dir",
        default="artifacts/phase1",
        help="Output directory for extracted patches and YOLO dataset",
    )
    parser.add_argument("--tile-size", type=int, default=640, help="Output patch side length in pixels")
    parser.add_argument(
        "--padding-ratio",
        type=float,
        default=0.2,
        help="Padding around annotation bounding box (relative to max bbox side)",
    )
    parser.add_argument(
        "--spline-points",
        type=int,
        default=128,
        help="Number of points used to densify spline annotations",
    )
    parser.add_argument(
        "--train-split",
        type=float,
        default=0.8,
        help="Train split ratio performed at slide level",
    )
    parser.add_argument("--random-seed", type=int, default=42, help="Seed for train/val split")
    parser.add_argument("--class-name", default="glomerulus", help="YOLO class name")
    parser.add_argument("--class-id", type=int, default=0, help="YOLO class id")
    parser.add_argument(
        "--reference-image",
        default="",
        help="Optional RGB patch image used as Macenko target",
    )
    parser.add_argument(
        "--min-mask-area-px",
        type=int,
        default=64,
        help="Minimum resized mask area required to keep a sample",
    )
    parser.add_argument(
        "--disable-stain-normalization",
        action="store_true",
        help="Disable Macenko normalization",
    )
    parser.add_argument(
        "--disable-raw-export",
        action="store_true",
        help="Do not export raw patches",
    )
    parser.add_argument(
        "--dry-run-limit",
        type=int,
        default=None,
        help="Optional cap on the number of samples to export",
    )
    parser.add_argument(
        "--bg-ratio",
        type=float,
        default=0.2,
        help="Ratio of background patches to extract relative to positive patches",
    )
    parser.add_argument(
        "--jitter-ratio",
        type=float,
        default=0.1,
        help="Range of random offset to add during positive patch extraction (0.0 to 0.5)",
    )
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = build_arg_parser()
    args = parser.parse_args()
    config = Phase1Config.from_namespace(args)

    try:
        summary = run_phase1(config)
    except (ValueError, RuntimeError, StainNormalizationError, SlideReadError) as exc:
        LOGGER.error("Phase 1 failed: %s", exc)
        raise SystemExit(1) from exc

    LOGGER.info("Phase 1 completed successfully")
    LOGGER.info("Summary: %s", json.dumps(summary, indent=2))


def _prepare_output_paths(config: Phase1Config) -> dict[str, Path]:
    root = config.output_dir
    dataset_root = root / "yolo_dataset"

    output_paths = {
        "root": root,
        "dataset_root": dataset_root,
        "images_train_dir": dataset_root / "images" / "train",
        "images_val_dir": dataset_root / "images" / "val",
        "labels_train_dir": dataset_root / "labels" / "train",
        "labels_val_dir": dataset_root / "labels" / "val",
        "masks_dir": root / "masks",
        "raw_patches_dir": root / "patches" / "raw",
        "annotation_index_csv": root / "annotations" / "annotation_index.csv",
        "metadata_csv": root / "reports" / "phase1_metadata.csv",
        "summary_json": root / "reports" / "phase1_summary.json",
        "split_json": root / "reports" / "slide_split.json",
    }

    dirs_to_create = [
        output_paths["images_train_dir"],
        output_paths["images_val_dir"],
        output_paths["labels_train_dir"],
        output_paths["labels_val_dir"],
        output_paths["masks_dir"],
        output_paths["annotation_index_csv"].parent,
        output_paths["metadata_csv"].parent,
    ]
    if config.keep_raw_patches:
        dirs_to_create.append(output_paths["raw_patches_dir"])

    for path in dirs_to_create:
        path.mkdir(parents=True, exist_ok=True)

    return output_paths


def _split_image_path(output_paths: dict[str, Path], split: str, sample_id: str) -> Path:
    directory = output_paths["images_train_dir"] if split == "train" else output_paths["images_val_dir"]
    return directory / f"{sample_id}.png"


def _split_label_path(output_paths: dict[str, Path], split: str, sample_id: str) -> Path:
    directory = output_paths["labels_train_dir"] if split == "train" else output_paths["labels_val_dir"]
    return directory / f"{sample_id}.txt"


def _save_rgb_png(path: Path, image_rgb) -> None:
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(str(path), bgr)
    if not ok:
        raise RuntimeError(f"Failed to write image: {path}")


def _save_mask_png(path: Path, mask) -> None:
    mask_u8 = (mask.astype("uint8") * 255) if mask.max() <= 1 else mask.astype("uint8")
    ok = cv2.imwrite(str(path), mask_u8)
    if not ok:
        raise RuntimeError(f"Failed to write mask: {path}")


def _write_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        output_path.write_text("", encoding="utf-8")
        return

    fieldnames = list(rows[0].keys())
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
