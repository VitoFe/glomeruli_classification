from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    from scipy.interpolate import splev, splprep
except Exception:  # fallback
    splprep = None
    splev = None


@dataclass(slots=True)
class SlidePair:
    slide_id: str
    svs_path: Path
    xml_path: Path


@dataclass(slots=True)
class Annotation:
    slide_id: str
    annotation_name: str
    annotation_type: str
    points: np.ndarray

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """xmin, ymin, xmax, ymax in level-0 coordinates."""
        mins = self.points.min(axis=0)
        maxs = self.points.max(axis=0)
        return float(mins[0]), float(mins[1]), float(maxs[0]), float(maxs[1])


def discover_slide_pairs(input_dir: Path) -> tuple[list[SlidePair], list[str]]:
    """match .svs/.xml files by shared stem."""
    svs_by_id = {path.stem: path for path in sorted(input_dir.glob("*.svs"))}
    xml_by_id = {path.stem: path for path in sorted(input_dir.glob("*.xml"))}

    warnings: list[str] = []
    missing_xml = sorted(set(svs_by_id) - set(xml_by_id))
    missing_svs = sorted(set(xml_by_id) - set(svs_by_id))

    for slide_id in missing_xml:
        warnings.append(f"Missing XML for slide {slide_id}")
    for slide_id in missing_svs:
        warnings.append(f"Missing SVS for annotation file {slide_id}")

    shared = sorted(set(svs_by_id) & set(xml_by_id))
    pairs = [
        SlidePair(slide_id=slide_id, svs_path=svs_by_id[slide_id], xml_path=xml_by_id[slide_id])
        for slide_id in shared
    ]
    return pairs, warnings


def parse_asap_xml(xml_path: Path, slide_id: str, spline_points: int = 128) -> list[Annotation]:
    tree = ET.parse(xml_path)
    root = tree.getroot()

    parsed: list[Annotation] = []
    for idx, ann_node in enumerate(root.findall(".//Annotation")):
        ann_name = ann_node.attrib.get("Name", f"Annotation {idx}")
        ann_type = ann_node.attrib.get("Type", "Polygon")

        points = _parse_coordinate_nodes(ann_node.findall("./Coordinates/Coordinate"))
        if points.shape[0] < 3:
            continue

        if ann_type.lower() == "spline":
            points = _densify_spline(points, target_points=spline_points)

        points = _ensure_valid_polygon(points)
        if points.shape[0] < 3:
            continue

        parsed.append(
            Annotation(
                slide_id=slide_id,
                annotation_name=ann_name,
                annotation_type=ann_type,
                points=points,
            )
        )

    return parsed


def build_annotation_index_rows(annotations: Iterable[Annotation]) -> list[dict[str, str | int | float]]:
    rows: list[dict[str, str | int | float]] = []
    for annotation in annotations:
        x0, y0, x1, y1 = annotation.bbox
        rows.append(
            {
                "slide_id": annotation.slide_id,
                "annotation_name": annotation.annotation_name,
                "annotation_type": annotation.annotation_type,
                "num_points": int(annotation.points.shape[0]),
                "bbox_xmin": round(x0, 3),
                "bbox_ymin": round(y0, 3),
                "bbox_xmax": round(x1, 3),
                "bbox_ymax": round(y1, 3),
            }
        )
    return rows


def _parse_coordinate_nodes(nodes: Iterable[ET.Element]) -> np.ndarray:
    entries: list[tuple[int, float, float]] = []
    for node in nodes:
        try:
            order = int(node.attrib.get("Order", len(entries)))
            x_val = float(node.attrib["X"])
            y_val = float(node.attrib["Y"])
        except (KeyError, TypeError, ValueError):
            continue
        entries.append((order, x_val, y_val))

    entries.sort(key=lambda item: item[0])
    if not entries:
        return np.empty((0, 2), dtype=np.float32)

    points = np.array([(x_val, y_val) for _, x_val, y_val in entries], dtype=np.float32)
    return points


def _ensure_valid_polygon(points: np.ndarray) -> np.ndarray:
    # this drops duplicate closing points and consecutive duplicates
    if points.shape[0] < 3:
        return points

    cleaned = [points[0]]
    for point in points[1:]:
        if np.linalg.norm(point - cleaned[-1]) > 1e-6:
            cleaned.append(point)

    polygon = np.asarray(cleaned, dtype=np.float32)
    if polygon.shape[0] > 1 and np.linalg.norm(polygon[0] - polygon[-1]) <= 1e-6:
        polygon = polygon[:-1]
    return polygon


def _densify_spline(points: np.ndarray, target_points: int) -> np.ndarray:
    points = _ensure_valid_polygon(points)
    if points.shape[0] < 3 or target_points <= points.shape[0]:
        return points

    if splprep is not None and splev is not None:
        try:
            closed = points
            if np.linalg.norm(points[0] - points[-1]) > 1e-6:
                closed = np.vstack([points, points[0]])

            tck, _ = splprep([closed[:, 0], closed[:, 1]], s=0.0, per=True)
            u_vals = np.linspace(0.0, 1.0, target_points, endpoint=False)
            x_new, y_new = splev(u_vals, tck)
            dense = np.column_stack([x_new, y_new]).astype(np.float32)
            return _ensure_valid_polygon(dense)
        except Exception:
            pass

    return _linear_resample_closed_polygon(points, target_points)


def _linear_resample_closed_polygon(points: np.ndarray, target_points: int) -> np.ndarray:
    # just a fallback if scipy spline fitting is not available (some colab env gave errors)
    if np.linalg.norm(points[0] - points[-1]) > 1e-6:
        points = np.vstack([points, points[0]])

    deltas = np.diff(points, axis=0)
    segment_lengths = np.linalg.norm(deltas, axis=1)
    perimeter = float(segment_lengths.sum())
    if perimeter <= 0.0:
        return points[:-1]

    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    targets = np.linspace(0.0, perimeter, target_points, endpoint=False)

    out: list[np.ndarray] = []
    seg_idx = 0
    for dist in targets:
        while seg_idx < len(segment_lengths) - 1 and cumulative[seg_idx + 1] < dist:
            seg_idx += 1

        start = points[seg_idx]
        end = points[seg_idx + 1]
        seg_len = segment_lengths[seg_idx]
        if seg_len <= 0:
            out.append(start.copy())
            continue

        local_t = (dist - cumulative[seg_idx]) / seg_len
        out.append(start + local_t * (end - start))

    return _ensure_valid_polygon(np.asarray(out, dtype=np.float32))
