from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import normalized_mutual_info_score as nmi


def _subtract_slide_mean(emb: np.ndarray, slide_ids: np.ndarray) -> np.ndarray:
    """Per-slide mean subtraction"""
    out = emb.astype(np.float64, copy=True)
    for slide in np.unique(slide_ids):
        mask = slide_ids == slide
        out[mask] -= out[mask].mean(axis=0)
    return out


def pc1_of(run_dir: Path) -> pd.Series:
    """Load saved embeddings for a phase3 run and return PC1 indexed by sample_id.    """
    emb_path = run_dir / "features" / "embeddings.npy"
    idx_path = run_dir / "features" / "feature_index.csv"
    if not emb_path.exists() or not idx_path.exists():
        raise FileNotFoundError(
            f"Missing embeddings for run at {run_dir} "
            f"(expected {emb_path} and {idx_path})"
        )
    emb = np.load(emb_path)
    index = pd.read_csv(idx_path)
    ids = index["sample_id"]
    emb = _subtract_slide_mean(emb, index["slide_id"].to_numpy())
    pc1 = PCA(n_components=2, random_state=42).fit_transform(emb)[:, 0]
    return pd.Series(pc1, index=ids, name="pc1")


def foreground_fraction(run_dir: Path, sample_ids) -> pd.Series:
    """Fraction of non-black pixels per crop — proxy for framing/clipping."""
    crops_dir = run_dir / "crops"
    out = {}
    for sid in sample_ids:
        path = crops_dir / f"{sid}.png"
        img = cv2.imread(str(path))
        if img is None:
            continue
        out[sid] = float((img.max(axis=2) > 0).mean())
    return pd.Series(out, name="foreground_fraction")


def load_area(phase1_dir: Path) -> pd.Series:
    """Glomerulus mask area (pixels) per sample_id, from Phase 1 metadata."""
    meta_path = phase1_dir / "reports" / "phase1_metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"phase1_metadata.csv not found at {meta_path}")
    meta = pd.read_csv(meta_path).set_index("sample_id")
    if "mask_area_px" not in meta.columns:
        raise KeyError("mask_area_px column not found in phase1_metadata.csv")
    return meta["mask_area_px"].rename("area")


def slide_independence(run_dir: Path) -> dict | None:
    """NMI between HDBSCAN cluster label and slide_id, if cluster_assignments.csv exists."""
    assign_path = run_dir / "reports" / "cluster_assignments.csv"
    if not assign_path.exists():
        return None
    df = pd.read_csv(assign_path)
    if "hdbscan_label" not in df.columns or "slide_id" not in df.columns:
        return None
    d = df[df["hdbscan_label"] != -1]
    if d["hdbscan_label"].nunique() < 2 or d.empty:
        return None
    score = nmi(d["slide_id"], d["hdbscan_label"])
    purity = (
        pd.crosstab(d["hdbscan_label"], d["slide_id"]).max(axis=1)
        / pd.crosstab(d["hdbscan_label"], d["slide_id"]).sum(axis=1)
    )
    return {
        "nmi": round(float(score), 3),
        "n_clusters": int(d["hdbscan_label"].nunique()),
        "n_noise": int((df["hdbscan_label"] == -1).sum()),
        "min_purity": round(float(purity.min()), 3),
        "max_purity": round(float(purity.max()), 3),
    }


def round_or_na(x, ndigits=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else round(x, ndigits)


def run_diagnostics(
    phase1_dir: Path,
    runs: dict[str, Path],
    base_label: str,
) -> str:
    area = load_area(phase1_dir)

    pc1_by_run: dict[str, pd.Series] = {}
    ff_by_run: dict[str, pd.Series] = {}
    confound_rows = []
    slide_rows = []

    for label, run_dir in runs.items():
        pc1 = pc1_of(run_dir)
        ff = foreground_fraction(run_dir, pc1.index)
        pc1_by_run[label] = pc1
        ff_by_run[label] = ff

        j = pd.concat({"pc1": pc1, "area": area, "ff": ff}, axis=1).dropna()
        rho_area = spearmanr(j["pc1"], j["area"])[0] if len(j) > 1 else float("nan")
        rho_ff = spearmanr(j["pc1"], j["ff"])[0] if len(j) > 1 else float("nan")
        confound_rows.append(
            {
                "model": label,
                "n": len(j),
                "rho(PC1, area)": round_or_na(rho_area),
                "rho(PC1, foreground_fraction)": round_or_na(rho_ff),
            }
        )

        slide_info = slide_independence(run_dir)
        if slide_info is not None:
            slide_rows.append({"model": label, **slide_info})

    if base_label not in pc1_by_run:
        raise KeyError(f"--base '{base_label}' not found among --runs labels: {list(runs)}")
    base_pc1 = pc1_by_run[base_label]

    agreement_rows = []
    for label, pc1 in pc1_by_run.items():
        j = pd.concat({"this": pc1, "base": base_pc1}, axis=1).dropna()
        rho = spearmanr(j["this"], j["base"])[0] if len(j) > 1 else float("nan")
        agreement_rows.append(
            {"model": label, f"rho(PC1, PC1_{base_label})": round_or_na(rho), "n": len(j)}
        )

    return _render_markdown(confound_rows, agreement_rows, slide_rows, base_label)


def _render_markdown(confound_rows, agreement_rows, slide_rows, base_label) -> str:
    lines = ["# Phase 3 Diagnostics Report", ""]

    lines.append("## Confound checks (per model)")
    lines.append("")
    lines.append(
        "Low |rho| (roughly < 0.3) indicates PC1 is not explained by glomerulus "
        "size or crop framing — i.e. the axis is more likely to reflect genuine "
        "morphology rather than an artefact. "
        "Note: rho(PC1, foreground_fraction) is only meaningful for mask_mode='hard' "
        "or 'soft'; for mask_mode='none' all pixels are tissue so the column will "
        "show n/a."
    )
    lines.append("")
    df = pd.DataFrame(confound_rows)
    lines.append(df.to_markdown(index=False))
    lines.append("")

    lines.append(f"## Cross-model PC1 agreement (vs. base = `{base_label}`)")
    lines.append("")
    lines.append(
        "High |rho| means two models order the crops the same way along PC1 "
        "(sign may flip — PCA sign is arbitrary, only magnitude indicates agreement)."
    )
    lines.append("")
    df2 = pd.DataFrame(agreement_rows)
    lines.append(df2.to_markdown(index=False))
    lines.append("")

    if slide_rows:
        lines.append("## Slide independence (HDBSCAN clusters vs. slide_id)")
        lines.append("")
        lines.append(
            "Low NMI (roughly < 0.3) indicates clusters are not simply recovering "
            "slide identity / batch effects."
        )
        lines.append("")
        df3 = pd.DataFrame(slide_rows)
        lines.append(df3.to_markdown(index=False))
        lines.append("")

    return "\n".join(lines)


def _parse_runs(run_args: list[str]) -> dict[str, Path]:
    runs = {}
    for item in run_args:
        if ":" not in item:
            raise argparse.ArgumentTypeError(
                f"--runs entries must be 'label:path', got: {item!r}"
            )
        label, path = item.split(":", 1)
        runs[label] = Path(path)
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-dir", required=True, type=Path)
    parser.add_argument(
        "--runs",
        required=True,
        nargs="+",
        help="One or more label:path pairs, e.g. hard:artifacts/phase3_hard",
    )
    parser.add_argument(
        "--base",
        default=None,
        help="Label (from --runs) to use as the PC1 comparison baseline. "
        "Defaults to the first --runs entry.",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Path to write the Markdown report. If omitted, prints to stdout.",
    )
    args = parser.parse_args()

    runs = _parse_runs(args.runs)
    base_label = args.base or next(iter(runs))

    report = run_diagnostics(args.phase1_dir, runs, base_label)

    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(report, encoding="utf-8")
        print(f"Wrote report to {args.report_out}")
    else:
        print(report)


if __name__ == "__main__":
    main()
