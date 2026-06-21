from __future__ import annotations

from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class Phase1Config:
    input_dir: Path
    output_dir: Path
    tile_size: int = 640
    padding_ratio: float = 0.2
    spline_points: int = 128
    train_split: float = 0.8
    random_seed: int = 42
    class_name: str = "glomerulus"
    class_id: int = 0
    normalize_stain: bool = True
    keep_raw_patches: bool = True
    reference_image: Path | None = None
    min_mask_area_px: int = 64
    dry_run_limit: int | None = None
    bg_ratio: float = 0.2
    jitter_ratio: float = 0.1

    @classmethod
    def from_namespace(cls, args: Namespace) -> "Phase1Config":
        return cls(
            input_dir=Path(args.input_dir),
            output_dir=Path(args.output_dir),
            tile_size=args.tile_size,
            padding_ratio=args.padding_ratio,
            spline_points=args.spline_points,
            train_split=args.train_split,
            random_seed=args.random_seed,
            class_name=args.class_name,
            class_id=args.class_id,
            normalize_stain=not args.disable_stain_normalization,
            keep_raw_patches=not args.disable_raw_export,
            reference_image=Path(args.reference_image) if args.reference_image else None,
            min_mask_area_px=args.min_mask_area_px,
            dry_run_limit=args.dry_run_limit,
            bg_ratio=getattr(args, "bg_ratio", 0.2),
            jitter_ratio=getattr(args, "jitter_ratio", 0.1),
        )

    def validate(self) -> None:
        if not self.input_dir.exists() or not self.input_dir.is_dir():
            raise ValueError(f"Input directory does not exist: {self.input_dir}")

        if self.tile_size <= 0:
            raise ValueError("tile_size must be > 0")

        if not 0.0 <= self.padding_ratio <= 2.0:
            raise ValueError("padding_ratio must be between 0 and 2")

        if self.spline_points < 8:
            raise ValueError("spline_points must be >= 8")

        if not 0.1 <= self.train_split <= 0.95:
            raise ValueError("train_split must be between 0.1 and 0.95")

        if self.class_id < 0:
            raise ValueError("class_id must be >= 0")

        if self.min_mask_area_px < 1:
            raise ValueError("min_mask_area_px must be >= 1")

        if self.dry_run_limit is not None and self.dry_run_limit < 1:
            raise ValueError("dry_run_limit must be >= 1 when provided")

        if self.reference_image is not None and not self.reference_image.exists():
            raise ValueError(f"Reference image does not exist: {self.reference_image}")

        if self.bg_ratio < 0.0:
            raise ValueError("bg_ratio must be >= 0.0")

        if not 0.0 <= self.jitter_ratio <= 0.5:
            raise ValueError("jitter_ratio must be between 0.0 and 0.5")
