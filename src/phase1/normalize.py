from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class StainNormalizationError(RuntimeError):
    """stain normalization cannot be initialized or applied."""


class MacenkoStainNormalizer:
    """wrapper around tiatoolbox Macenko normalizer."""

    def __init__(self) -> None:
        self._backend_name = "tiatoolbox"
        self._normalizer = None

        try:
            from tiatoolbox.tools.stainnorm import MacenkoNormalizer
            self._normalizer = MacenkoNormalizer()
        except Exception: # tiatoolbox unavailable
            self._backend_name = "numpy"
            self._normalizer = _NumpyMacenkoNormalizer()

        self._is_fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def backend_name(self) -> str:
        return self._backend_name

    def fit(self, target_image: np.ndarray) -> None:
        """Fit normalizer from an RGB uint8 target image."""
        self._normalizer.fit(_ensure_rgb_uint8(target_image))
        self._is_fitted = True

    def transform(self, image: np.ndarray) -> np.ndarray:
        if not self._is_fitted:
            raise StainNormalizationError("Macenko norm was not fitted before transform")

        transformed = self._normalizer.transform(_ensure_rgb_uint8(image))
        transformed = np.asarray(transformed, dtype=np.float32)
        transformed = np.clip(transformed, 0.0, 255.0).astype(np.uint8)
        return transformed


def load_rgb_image(path: Path) -> np.ndarray:
    # convert BGR->RGB
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise StainNormalizationError(f"Cannot load reference image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def is_mostly_background(image: np.ndarray, white_threshold: int = 220, ratio: float = 0.85) -> bool:
    # heuristic check for mostly bright background regions
    image_u8 = _ensure_rgb_uint8(image)
    bright = np.all(image_u8 >= white_threshold, axis=2)
    return float(bright.mean()) >= ratio


def _ensure_rgb_uint8(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3:
        raise StainNormalizationError("Expected RGB image with shape [H, W, 3]")

    if image.dtype != np.uint8:
        clipped = np.clip(image, 0, 255)
        return clipped.astype(np.uint8)
    return image


class _NumpyMacenkoNormalizer:
    """NumPy Macenko implementation as fallback."""

    def __init__(self, alpha: float = 1.0, beta: float = 0.15) -> None:
        self.alpha = alpha
        self.beta = beta
        self.target_stain_matrix: np.ndarray | None = None
        self.target_max_concentration: np.ndarray | None = None

    def fit(self, target_image: np.ndarray) -> None:
        stain_matrix, concentrations = self._get_stain_matrix_and_concentrations(target_image)
        max_conc = np.percentile(concentrations, 99, axis=1)

        self.target_stain_matrix = stain_matrix
        self.target_max_concentration = np.clip(max_conc, 1e-6, None)

    def transform(self, image: np.ndarray) -> np.ndarray:
        if self.target_stain_matrix is None or self.target_max_concentration is None:
            raise StainNormalizationError("NumPy Macenko normalizer not fitted")

        src_stain_matrix, src_concentrations = self._get_stain_matrix_and_concentrations(image)
        src_max_conc = np.percentile(src_concentrations, 99, axis=1)
        src_max_conc = np.clip(src_max_conc, 1e-6, None)

        concentrations_norm = src_concentrations * (
            self.target_max_concentration[:, None] / src_max_conc[:, None]
        )
        od_norm = self.target_stain_matrix @ concentrations_norm

        i_norm = 255.0 * np.exp(-od_norm)
        h, w = image.shape[:2]
        out = i_norm.T.reshape(h, w, 3)
        out = np.clip(out, 0.0, 255.0).astype(np.uint8)
        return out

    def _get_stain_matrix_and_concentrations(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rgb = _ensure_rgb_uint8(image)
        od = _rgb_to_od(rgb)

        od_2d = od.reshape((-1, 3))
        valid = np.all(od_2d > self.beta, axis=1)
        od_hat = od_2d[valid]
        if od_hat.shape[0] < 10:
            raise StainNormalizationError("Not enough tissue pixels for Macenko normalization")

        eig_vals, eig_vecs = np.linalg.eigh(np.cov(od_hat, rowvar=False))
        principal = eig_vecs[:, np.argsort(eig_vals)[::-1][:2]]

        projected = od_hat @ principal
        phi = np.arctan2(projected[:, 1], projected[:, 0])
        min_phi = np.percentile(phi, self.alpha)
        max_phi = np.percentile(phi, 100 - self.alpha)

        v1 = principal @ np.array([np.cos(min_phi), np.sin(min_phi)])
        v2 = principal @ np.array([np.cos(max_phi), np.sin(max_phi)])
        stain_matrix = np.stack([v1, v2], axis=1)

        if stain_matrix[0, 0] < stain_matrix[0, 1]:
            stain_matrix = stain_matrix[:, [1, 0]]

        norm = np.linalg.norm(stain_matrix, axis=0, keepdims=True)
        stain_matrix = stain_matrix / np.clip(norm, 1e-6, None)

        concentrations, *_ = np.linalg.lstsq(stain_matrix, od_2d.T, rcond=None)
        concentrations = np.clip(concentrations, 0.0, None)
        return stain_matrix, concentrations


def _rgb_to_od(rgb: np.ndarray) -> np.ndarray:
    rgb_f = rgb.astype(np.float32)
    rgb_f = np.clip(rgb_f, 1.0, 255.0)
    return -np.log(rgb_f / 255.0)
