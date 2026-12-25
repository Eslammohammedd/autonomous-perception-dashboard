"""Deterministic regression tests for unified filtered detection rendering and CSV consistency."""

from __future__ import annotations

import numpy as np

from src.perception_pipeline import (
    detections_to_csv_rows,
    filter_and_format_detections,
    render_detections_on_frame,
    summarize_detections,
)

RAW_MULTI_CLASS = [
    (0, 0.91, 20.0, 40.0, 120.0, 140.0),   # car
    (0, 0.42, 150.0, 50.0, 230.0, 130.0),  # car (lower conf)
    (1, 0.78, 250.0, 30.0, 360.0, 160.0),  # truck
    (2, 0.85, 380.0, 60.0, 420.0, 180.0),  # pedestrian
    (3, 0.65, 440.0, 70.0, 500.0, 175.0),  # cyclist
]


def _blank_frame() -> np.ndarray:
    return np.zeros((240, 640, 3), dtype=np.uint8)


def test_filter_and_render_consistency_across_class_modes():
    frame = _blank_frame()

    # Car only
    cars = filter_and_format_detections(RAW_MULTI_CLASS, (240, 640), conf_threshold=0.30, allowed_classes=["car"])
    _, n_car = render_detections_on_frame(frame, cars)
    assert len(cars) == n_car == len(detections_to_csv_rows(cars)) == 2
    assert summarize_detections(cars, 10.0)["class_counts"]["pedestrian"] == 0

    # Pedestrian only
    peds = filter_and_format_detections(RAW_MULTI_CLASS, (240, 640), conf_threshold=0.30, allowed_classes=["pedestrian"])
    _, n_ped = render_detections_on_frame(frame, peds)
    assert len(peds) == n_ped == len(detections_to_csv_rows(peds)) == 1
    assert peds[0].label == "pedestrian"

    # All classes
    all_dets = filter_and_format_detections(RAW_MULTI_CLASS, (240, 640), conf_threshold=0.30, allowed_classes=["car", "truck", "pedestrian", "cyclist"])
    rendered_img, n_all = render_detections_on_frame(frame, all_dets)
    assert len(all_dets) == n_all == len(detections_to_csv_rows(all_dets)) == 5
    assert rendered_img.shape == frame.shape
    assert np.any(rendered_img != frame)

    # No selected classes -> 0 rendered boxes, image unchanged
    none_dets = filter_and_format_detections(RAW_MULTI_CLASS, (240, 640), conf_threshold=0.30, allowed_classes=[])
    unchanged, n_none = render_detections_on_frame(frame, none_dets)
    assert len(none_dets) == n_none == len(detections_to_csv_rows(none_dets)) == 0
    assert np.array_equal(unchanged, frame)


def test_empty_detections_and_confidence_threshold_changes():
    frame = _blank_frame()
    empty = filter_and_format_detections([], (240, 640), conf_threshold=0.30)
    _, n_empty = render_detections_on_frame(frame, empty)
    assert n_empty == 0

    high_conf = filter_and_format_detections(RAW_MULTI_CLASS, (240, 640), conf_threshold=0.80)
    _, n_high = render_detections_on_frame(frame, high_conf)
    assert len(high_conf) == n_high == 2
    assert all(d.confidence >= 0.80 for d in high_conf)
