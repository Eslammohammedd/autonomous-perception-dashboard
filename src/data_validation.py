"""YOLO / KITTI object detection dataset validation utilities.

Validates YOLO label files (class ID range, normalized bounding box bounds [0, 1],
positive widths/heights) and image-label pairing before training or evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Set

KITTI_4_CLASSES = ("car", "truck", "pedestrian", "cyclist")


@dataclass(frozen=True)
class YoloLabelValidationReport:
    """Summary of YOLO annotation validation."""

    files_checked: int
    boxes_checked: int
    invalid_lines: List[str] = field(default_factory=list)
    missing_label_files: List[str] = field(default_factory=list)


def validate_yolo_label_file(label_path: Path, num_classes: int = 4) -> tuple[int, List[str]]:
    """Validate a single YOLO .txt label file; returns (box_count, error_messages)."""
    errors: List[str] = []
    boxes = 0
    if not label_path.exists():
        return 0, [f"Missing label file: {label_path}"]

    for line_no, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = raw.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 5:
            errors.append(f"{label_path.name}:{line_no}: expected 5 fields, got {len(parts)}")
            continue
        try:
            cls_id = int(parts[0])
            xc, yc, w, h = (float(x) for x in parts[1:])
        except ValueError:
            errors.append(f"{label_path.name}:{line_no}: non-numeric annotation value")
            continue

        if not (0 <= cls_id < num_classes):
            errors.append(f"{label_path.name}:{line_no}: class id {cls_id} outside [0, {num_classes - 1}]")
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            errors.append(f"{label_path.name}:{line_no}: box ({xc}, {yc}, {w}, {h}) outside normalized (0,1] bounds")
        boxes += 1

    return boxes, errors


def validate_yolo_dataset_pairs(
    image_paths: Iterable[Path],
    labels_dir: Path,
    num_classes: int = 4,
) -> YoloLabelValidationReport:
    """Validate matching YOLO label files for a sequence of images."""
    invalid: List[str] = []
    missing: List[str] = []
    files_checked = 0
    boxes_checked = 0

    for img in image_paths:
        files_checked += 1
        lbl = labels_dir / f"{img.stem}.txt"
        if not lbl.exists():
            missing.append(lbl.name)
            continue
        n_boxes, errs = validate_yolo_label_file(lbl, num_classes=num_classes)
        boxes_checked += n_boxes
        invalid.extend(errs)

    return YoloLabelValidationReport(
        files_checked=files_checked,
        boxes_checked=boxes_checked,
        invalid_lines=invalid,
        missing_label_files=missing,
    )


def check_split_stem_overlap(split_a: Iterable[Path], split_b: Iterable[Path]) -> Set[str]:
    """Return image filename stems appearing in both splits."""
    return {p.stem for p in split_a} & {p.stem for p in split_b}
