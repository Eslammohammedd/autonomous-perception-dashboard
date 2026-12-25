"""Unit tests for src/perception_pipeline.py covering frame validation, clamping, and filtering."""
import numpy as np
import pytest

from src.perception_pipeline import (
    KITTI_4_CLASS_MAP,
    clamp_bbox,
    detections_to_csv_rows,
    filter_and_format_detections,
    summarize_detections,
    validate_frame,
)


def test_validate_frame_valid_and_invalid():
    assert validate_frame(np.zeros((480, 640, 3), dtype=np.uint8)) == (480, 640)
    with pytest.raises(ValueError, match="ndarray"):
        validate_frame(None)
    with pytest.raises(ValueError, match="3D image"):
        validate_frame(np.zeros((480, 640), dtype=np.uint8))
    with pytest.raises(ValueError, match="positive"):
        validate_frame(np.zeros((0, 640, 3), dtype=np.uint8))


def test_clamp_bbox_outside_image_bounds():
    assert clamp_bbox(-20.0, -10.0, 900.0, 700.0, width=640, height=480) == (0.0, 0.0, 640.0, 480.0)


def test_filter_and_format_detections_empty_unknown_and_clamped():
    assert filter_and_format_detections([], frame_shape=(480, 640)) == []
    raw = [
        (0, 0.91, -15.0, 10.0, 200.0, 180.0),  # car, clamped
        (2, 0.25, 10.0, 10.0, 50.0, 90.0),     # below threshold
        (99, 0.99, 10.0, 10.0, 50.0, 90.0),    # unknown class id
        (3, 0.78, 100.0, 100.0, 160.0, 210.0), # cyclist
    ]
    dets = filter_and_format_detections(raw, frame_shape=(480, 640), conf_threshold=0.30, allowed_classes=["car", "cyclist"])
    assert len(dets) == 2
    assert dets[0].label == "car" and dets[0].x1 == 0.0
    assert dets[1].label == "cyclist"

    summary = summarize_detections(dets, latency_ms=25.0)
    assert summary["total_objects"] == 2
    assert summary["class_counts"]["car"] == 1
    assert summary["class_counts"]["cyclist"] == 1
    assert summary["estimated_fps"] == 40.0

    rows = detections_to_csv_rows(dets)
    assert len(rows) == 2 and set(rows[0].keys()) == {"class_id", "label", "confidence", "x1", "y1", "x2", "y2"}
    assert KITTI_4_CLASS_MAP[0] == "car"
