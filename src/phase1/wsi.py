from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .annotations import Annotation, _ensure_valid_polygon

try:
    import openslide
except Exception:
    openslide = None


class SlideReadError(RuntimeError):
    """SVS slide cannot be opened or read."""


@dataclass(slots=True)
class PatchSample:
    """Extracted patch and derived supervision signals for a single annotation."""

    image: np.ndarray
    mask: np.ndarray
    polygon_norm: np.ndarray
    crop_bbox_l0: tuple[int, int, int, int]
    source_bbox_l0: tuple[int, int, int, int]
    mask_area_px: int


class OpenSlideReader:
    """wrapper around OpenSlide for level-0 region extraction."""

    def __init__(self, svs_path: Path) -> None:
        if openslide is None:
            raise SlideReadError(
                "OpenSlide is not available."
            )

        self.svs_path = svs_path
        try:
            self._slide = openslide.OpenSlide(str(svs_path))
        except Exception as exc:
            raise SlideReadError(f"Failed to open slide {svs_path}: {exc}") from exc

        self.width, self.height = self._slide.dimensions

    def close(self) -> None:
        self._slide.close()

    def __enter__(self) -> "OpenSlideReader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def read_region_rgb(self, x: int, y: int, width: int, height: int) -> np.ndarray:
        """Read level-0 region and return an RGB uint8 numpy array."""
        width = max(1, int(width))
        height = max(1, int(height))
        x = int(x)
        y = int(y)

        region = self._slide.read_region((x, y), 0, (width, height)).convert("RGB")
        return np.asarray(region, dtype=np.uint8)


def extract_patch_from_annotation(
    reader: OpenSlideReader,
    annotation: Annotation,
    tile_size: int,
    padding_ratio: float,
    min_mask_area_px: int,
    jitter_ratio: float = 0.0,
    seed: int | None = None,
) -> PatchSample | None:
    points = annotation.points.astype(np.float32)
    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)

    source_bbox = (
        int(np.floor(x_min)),
        int(np.floor(y_min)),
        int(np.ceil(x_max)),
        int(np.ceil(y_max)),
    )

    crop_bbox = _compute_expanded_crop(
        x_min=float(x_min),
        y_min=float(y_min),
        x_max=float(x_max),
        y_max=float(y_max),
        slide_width=reader.width,
        slide_height=reader.height,
        padding_ratio=padding_ratio,
        jitter_ratio=jitter_ratio,
        seed=seed,
    )
    x0, y0, x1, y1 = crop_bbox

    crop_w = x1 - x0
    crop_h = y1 - y0
    if crop_w < 2 or crop_h < 2:
        return None

    image = reader.read_region_rgb(x0, y0, crop_w, crop_h)
    local_polygon = points - np.array([x0, y0], dtype=np.float32)

    mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
    poly_int = np.round(local_polygon).astype(np.int32)
    cv2.fillPoly(mask, [poly_int], 1)
    mask_area = int(mask.sum())
    if mask_area < min_mask_area_px:
        return None

    image_resized = cv2.resize(image, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
    mask_resized = cv2.resize(mask, (tile_size, tile_size), interpolation=cv2.INTER_NEAREST)

    scale_x = float(tile_size) / float(crop_w)
    scale_y = float(tile_size) / float(crop_h)
    polygon_px = local_polygon.copy()
    polygon_px[:, 0] *= scale_x
    polygon_px[:, 1] *= scale_y
    polygon_px = np.clip(polygon_px, 0.0, float(tile_size - 1))
    polygon_px = _ensure_valid_polygon(polygon_px)

    if polygon_px.shape[0] < 3:
        return None

    polygon_area = cv2.contourArea(polygon_px.astype(np.float32))
    if polygon_area < 1.0:
        return None

    polygon_norm = polygon_px / float(tile_size)
    polygon_norm = np.clip(polygon_norm, 0.0, 1.0)

    return PatchSample(
        image=image_resized,
        mask=mask_resized,
        polygon_norm=polygon_norm,
        crop_bbox_l0=crop_bbox,
        source_bbox_l0=source_bbox,
        mask_area_px=int(mask_resized.sum()),
    )


def extract_background_patch(
    reader: OpenSlideReader,
    x: int,
    y: int,
    tile_size: int,
) -> PatchSample:
    """Extract a background patch with no annotated objects."""
    image = reader.read_region_rgb(x, y, tile_size, tile_size)
    crop_bbox = (int(x), int(y), int(x + tile_size), int(y + tile_size))
    mask = np.zeros((tile_size, tile_size), dtype=np.uint8)
    polygon_norm = np.empty((0, 2), dtype=np.float32)
    return PatchSample(
        image=image,
        mask=mask,
        polygon_norm=polygon_norm,
        crop_bbox_l0=crop_bbox,
        source_bbox_l0=(0, 0, 0, 0),
        mask_area_px=0,
    )


def _compute_expanded_crop(
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    slide_width: int,
    slide_height: int,
    padding_ratio: float,
    jitter_ratio: float = 0.0,
    seed: int | None = None,
) -> tuple[int, int, int, int]:
    bbox_w = max(1.0, x_max - x_min)
    bbox_h = max(1.0, y_max - y_min)
    base = max(bbox_w, bbox_h)
    pad = base * padding_ratio

    x0 = int(np.floor(x_min - pad))
    y0 = int(np.floor(y_min - pad))
    x1 = int(np.ceil(x_max + pad))
    y1 = int(np.ceil(y_max + pad))

    if jitter_ratio > 0.0:
        limit = base * min(jitter_ratio, padding_ratio)
        if seed is not None:
            rng = np.random.default_rng(seed)
            dx = float(rng.uniform(-limit, limit))
            dy = float(rng.uniform(-limit, limit))
        else:
            dx = float(np.random.uniform(-limit, limit))
            dy = float(np.random.uniform(-limit, limit))
        x0 = int(np.floor(x0 + dx))
        y0 = int(np.floor(y0 + dy))
        x1 = int(np.ceil(x1 + dx))
        y1 = int(np.ceil(y1 + dy))

    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(int(slide_width), x1)
    y1 = min(int(slide_height), y1)

    if x1 <= x0:
        x1 = min(int(slide_width), x0 + 2)
    if y1 <= y0:
        y1 = min(int(slide_height), y0 + 2)
    return x0, y0, x1, y1



