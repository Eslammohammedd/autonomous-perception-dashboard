"""Integration tests verifying Autonomous streamlit_app.py uses src.perception_pipeline."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.perception_pipeline import detections_to_csv_rows, summarize_detections

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeTensorList:
    def __init__(self, data):
        self._data = data

    def tolist(self):
        return self._data


class _FakeBoxes:
    def __init__(self, cls_vals, conf_vals, xyxy_vals):
        self.cls = _FakeTensorList(cls_vals)
        self.conf = _FakeTensorList(conf_vals)
        self.xyxy = _FakeTensorList(xyxy_vals)

    def __len__(self):
        return len(self.cls._data)


def test_streamlit_app_imports_perception_pipeline():
    source = (REPO_ROOT / "streamlit_app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "src.perception_pipeline":
            imported.update(alias.name for alias in node.names)
    assert {"validate_frame", "filter_and_format_detections", "summarize_detections", "detections_to_csv_rows"}.issubset(imported)


def test_extract_pipeline_detections_clamps_and_summarizes():
    import streamlit_app

    scene = np.asarray(streamlit_app.make_sample_road_scene(), dtype=np.uint8)
    fake_res = SimpleNamespace(
        boxes=_FakeBoxes(
            cls_vals=[0, 2, 0],
            conf_vals=[0.88, 0.45, 0.12],
            xyxy_vals=[[-20.0, 10.0, 200.0, 400.0], [300.0, 100.0, 360.0, 260.0], [10.0, 10.0, 50.0, 50.0]],
        )
    )
    dets = streamlit_app.extract_pipeline_detections(fake_res, scene, conf_threshold=0.30, allowed_classes=["car", "pedestrian"])
    assert len(dets) == 2
    assert dets[0].x1 == 0.0 and dets[0].y2 == 360.0
    summary = summarize_detections(dets, latency_ms=25.0)
    assert summary["total_objects"] == 2
    assert summary["class_counts"]["car"] == 1
    assert len(detections_to_csv_rows(dets)) == 2
