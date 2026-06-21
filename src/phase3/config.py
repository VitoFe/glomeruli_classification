from __future__ import annotations

from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path

_VALID_CLUSTER_METHODS = frozenset({"kmeans", "hdbscan", "both"})
_VALID_REDUCERS = frozenset({"umap", "tsne", "both"})
_VALID_FEATURE_MODES = frozenset({"cls", "patches", "both"})
_VALID_MASK_MODES = frozenset({"hard", "soft", "none"})


@dataclass(slots=True)
class Phase3Config:
    phase1_dir: Path
    output_dir: Path = Path("artifacts/phase3")
    # Must be a valid HF repo id. "dinov2_vits14" is the torch.hub name and is
    # NOT loadable by AutoModel.from_pretrained — keep this consistent with the
    # argparse default in pipeline.py.
    model_name: str = "facebook/dinov2-base"
    device: str = "auto"
    crop_size: int = 224
    crop_padding_ratio: float = 0.1
    # How to handle the region outside the glomerulus mask when building crops:
    #   "hard" — zero the background to pure black (original behaviour). Note:
    #            a glomerulus-on-black field is out-of-distribution for a DINOv2
    #            model trained on natural images and can make the CLS token key
    #            on "blob silhouette on black", collapsing crops toward one mode.
    #   "soft" — feather the mask edge and attenuate (not zero) the surround, so
    #            there is no hard black cliff but the glomerulus still dominates.
    #   "none" — no masking; keep surrounding tissue context inside the bbox.
    # Run all three and compare — masking, not the encoder, may be the bottleneck.
    mask_mode: str = "hard"
    n_clusters: int = 6
    cluster_method: str = "both"
    reducer: str = "both"
    random_state: int = 42
    batch_size: int = 32
    dry_run: bool = False
    # Feature extraction mode:
    #   "cls"     — CLS token only (original behaviour)
    #   "patches" — mean of spatial patch tokens (better texture sensitivity)
    #   "both"    — CLS + mean patches concatenated (1536-dim before PCA)
    feature_mode: str = "patches"
    # When pooling patch tokens, weight each patch by its foreground (non-black)
    # fraction so the zeroed background does not dilute the embedding.
    mask_aware_pool: bool = True
    # PCA components applied to embeddings before clustering (0 = disabled).
    # Reducing from 768-D to ~64 PCs dramatically improves KMeans quality.
    pca_components: int = 64
    # Whiten PCA output (unit-variance, decorrelated axes). Disabled by default:
    # combined with L2 re-normalisation it spreads samples near-uniformly over a
    # high-dimensional sphere and collapses cluster compactness (silhouette ~0).
    pca_whiten: bool = False
    # Subtract per-slide mean from each embedding before clustering to remove
    # slide-level staining/batch drift and expose morphological variation.
    batch_correct: bool = True
    # UMAP dimensions used as input to HDBSCAN. Running HDBSCAN directly on
    # high-dimensional PCA space causes extreme noise (curse of dimensionality).
    # UMAP first collapses the manifold to a lower-dimensional space where local
    # density differences are meaningful. 0 = skip (HDBSCAN uses PCA embeddings).
    hdbscan_umap_components: int = 15

    @classmethod
    def from_namespace(cls, args: Namespace) -> Phase3Config:
        return cls(
            phase1_dir=Path(args.phase1_dir),
            output_dir=Path(args.output_dir),
            model_name=args.model_name,
            device=args.device,
            crop_size=args.crop_size,
            crop_padding_ratio=args.crop_padding_ratio,
            mask_mode=args.mask_mode,
            n_clusters=args.n_clusters,
            cluster_method=args.cluster_method,
            reducer=args.reducer,
            random_state=args.random_state,
            batch_size=args.batch_size,
            dry_run=args.dry_run,
            feature_mode=args.feature_mode,
            mask_aware_pool=args.mask_aware_pool,
            pca_components=args.pca_components,
            pca_whiten=args.pca_whiten,
            batch_correct=args.batch_correct,
            hdbscan_umap_components=args.hdbscan_umap_components,
        )

    def validate(self) -> None:
        if not self.phase1_dir.exists() or not self.phase1_dir.is_dir():
            raise ValueError(f"phase1_dir does not exist: {self.phase1_dir}")

        if self.crop_size <= 0:
            raise ValueError("crop_size must be > 0")

        if not 0.0 <= self.crop_padding_ratio <= 2.0:
            raise ValueError("crop_padding_ratio must be between 0 and 2")

        if self.mask_mode not in _VALID_MASK_MODES:
            raise ValueError(
                f"mask_mode must be one of {sorted(_VALID_MASK_MODES)}, got: {self.mask_mode!r}"
            )

        if self.n_clusters < 2:
            raise ValueError("n_clusters must be >= 2")

        if self.cluster_method not in _VALID_CLUSTER_METHODS:
            raise ValueError(
                f"cluster_method must be one of {sorted(_VALID_CLUSTER_METHODS)}, got: {self.cluster_method!r}"
            )

        if self.reducer not in _VALID_REDUCERS:
            raise ValueError(
                f"reducer must be one of {sorted(_VALID_REDUCERS)}, got: {self.reducer!r}"
            )

        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")

        if self.feature_mode not in _VALID_FEATURE_MODES:
            raise ValueError(
                f"feature_mode must be one of {sorted(_VALID_FEATURE_MODES)}, got: {self.feature_mode!r}"
            )

        if self.pca_components < 0:
            raise ValueError("pca_components must be >= 0 (0 = disabled)")

        if self.hdbscan_umap_components < 0:
            raise ValueError("hdbscan_umap_components must be >= 0 (0 = disabled)")