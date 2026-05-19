from __future__ import annotations

from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path

_VALID_MODEL_SIZES = frozenset({"n", "s", "m", "l", "x"})


@dataclass(slots=True)
class Phase2Config:
    phase1_dir: Path
    output_dir: Path = Path("artifacts/phase2")
    model_size: str = "m"
    epochs: int = 50
    batch: int = 16
    imgsz: int = 640
    device: str = "0"
    disable_mosaic: bool = False
    dry_run: bool = False

    @classmethod
    def from_namespace(cls, args: Namespace) -> Phase2Config:
        return cls(
            phase1_dir=Path(args.phase1_dir),
            output_dir=Path(args.output_dir),
            model_size=args.model_size,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            disable_mosaic=args.disable_mosaic,
            dry_run=args.dry_run,
        )

    def validate(self) -> None:
        if not self.phase1_dir.exists() or not self.phase1_dir.is_dir():
            raise ValueError(f"phase1_dir does not exist: {self.phase1_dir}")

        if self.model_size not in _VALID_MODEL_SIZES:
            raise ValueError(
                f"model_size must be one of {sorted(_VALID_MODEL_SIZES)}, got: {self.model_size!r}"
            )

        if self.epochs <= 0:
            raise ValueError("epochs must be > 0")

        if self.batch <= 0:
            raise ValueError("batch must be > 0")
