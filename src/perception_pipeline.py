"""Decoupled perception post-processing, bounding-box clamping, and telemetry utilities.

Provides pure, UI-independent functions for validating input frames, mapping KITTI
4-class IDs, clamping boxes to frame boundaries, filtering by confidence/class,
and exporting structured detection tables.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

KITTI_4_CLASS_MAP: Dict[int, str] = {
    0: "car",
    1: "truck",
    2: "pedestrian",
    3: "cyclist",
}


@dataclass(frozen=True)
class Detection:
    """Normalized, clamped object detection record."""

    class_id: int
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


def validate_frame(frame: Any) -> Tuple[int, int]:
    """Validate an RGB/BGR image frame and return (height, width)."""
    if not isinstance(frame, np.ndarray):
        raise ValueError("Input frame must be a NumPy ndarray.")
    if frame.ndim != 3 or frame.shape[2] not in (3, 4):
        raise ValueError(f"Expected 3D image (H, W, 3|4), got shape {frame.shape}.")
    height, width = int(frame.shape[0]), int(frame.shape[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"Frame dimensions must be positive, got ({height}, {width}).")
    return height, width


def clamp_bbox(
    x1: float, y1: float, x2: float, y2: float, width: int, height: int
) -> Tuple[float, float, float, float]:
    """Clamp bounding box coordinates cleanly within [0, width] x [0, height]."""
    cx1 = float(min(max(x1, 0.0), float(width)))
    cy1 = float(min(max(y1, 0.0), float(height)))
    cx2 = float(min(max(x2, cx1), float(width)))
    cy2 = float(min(max(y2, cy1), float(height)))
    return cx1, cy1, cx2, cy2


def filter_and_format_detections(
    raw_boxes: Iterable[Tuple[int, float, float, float, float, float]],
    frame_shape: Tuple[int, int],
    conf_threshold: float = 0.30,
    allowed_classes: Optional[Sequence[str]] = None,
) -> List[Detection]:
    """Filter raw (class_id, conf, x1, y1, x2, y2) tuples and clamp boxes to frame bounds."""
    height, width = frame_shape
    if height <= 0 or width <= 0:
        raise ValueError("frame_shape must contain positive (height, width).")
    if not (0.0 <= conf_threshold <= 1.0):
        raise ValueError(f"conf_threshold must be in [0, 1], got {conf_threshold}")

    allowed_set = {c.lower() for c in allowed_classes} if allowed_classes is not None else None
    results: List[Detection] = []

    for cls_id, conf, x1, y1, x2, y2 in raw_boxes:
        if cls_id not in KITTI_4_CLASS_MAP:
            continue
        if conf < conf_threshold:
            continue
        label = KITTI_4_CLASS_MAP[cls_id]
        if allowed_set is not None and label not in allowed_set:
            continue
        cx1, cy1, cx2, cy2 = clamp_bbox(x1, y1, x2, y2, width=width, height=height)
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        results.append(
            Detection(
                class_id=int(cls_id),
                label=label,
                confidence=round(float(conf), 4),
                x1=round(cx1, 2),
                y1=round(cy1, 2),
                x2=round(cx2, 2),
                y2=round(cy2, 2),
            )
        )
    return results


def summarize_detections(detections: Sequence[Detection], latency_ms: float) -> Dict[str, Any]:
    """Compute per-class counts and single-frame throughput summary."""
    counts = {name: 0 for name in KITTI_4_CLASS_MAP.values()}
    for det in detections:
        if det.label in counts:
            counts[det.label] += 1
    fps = round(1000.0 / latency_ms, 2) if latency_ms > 0 else 0.0
    return {
        "total_objects": len(detections),
        "class_counts": counts,
        "latency_ms": round(float(latency_ms), 2),
        "estimated_fps": fps,
    }


def detections_to_csv_rows(detections: Sequence[Detection]) -> List[Dict[str, Any]]:
    """Convert detections to flat dictionaries suitable for DataFrame or CSV export."""
    return [asdict(d) for d in detections]


CLASS_RGB_COLORS: Dict[str, Tuple[int, int, int]] = {
    "car": (6, 182, 212),
    "truck": (245, 158, 11),
    "pedestrian": (239, 68, 68),
    "cyclist": (34, 197, 94),
}


def render_detections_on_frame(
    frame_rgb: np.ndarray,
    detections: Sequence[Detection],
) -> Tuple[np.ndarray, int]:
    """Render ONLY the validated, filtered ``detections`` onto a copy of ``frame_rgb``.

    Guarantees that the rendered bounding-box count matches ``len(detections)`` and
    respects active confidence and class filters identically across image and video views.
    """
    import cv2

    validate_frame(frame_rgb)
    canvas = np.ascontiguousarray(frame_rgb.copy())
    rendered = 0
    for det in detections:
        color = CLASS_RGB_COLORS.get(det.label, (56, 189, 248))
        pt1 = (int(round(det.x1)), int(round(det.y1)))
        pt2 = (int(round(det.x2)), int(round(det.y2)))
        cv2.rectangle(canvas, pt1, pt2, color, 2)
        tag = f"{det.label} {det.confidence:.2f}"
        ty = max(pt1[1] - 6, 14)
        cv2.putText(canvas, tag, (pt1[0], ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
        rendered += 1
    return canvas, rendered
