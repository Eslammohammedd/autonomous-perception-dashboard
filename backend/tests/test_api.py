"""Automated tests for the experimental FastAPI Autonomous Perception backend."""

from __future__ import annotations

import io
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app

client = TestClient(app)


def test_health_endpoint_reports_benchmarks_and_status(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    body = res.json()
    assert body["weights_available"] is False
    assert body["historical_benchmarks"]["eval_952_images"]["l4_gpu_fps"] == 104.47
    assert body["historical_benchmarks"]["video_1000_frames_l4"]["with_deepsort_fps"] == 39.60


def test_historical_example_respects_class_and_confidence_filters():
    res = client.get("/api/v1/example/historical?conf=0.70&classes=car,pedestrian")
    assert res.status_code == 200
    body = res.json()
    assert body["mode"] == "historical_precomputed"
    assert all(d["label"] in {"car", "pedestrian"} and d["confidence"] >= 0.70 for d in body["detections"])
    assert body["total_objects"] == len(body["detections"]) == 3


def test_detect_image_fails_loudly_without_weights_never_fakes(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), color=(40, 40, 40)).save(buf, format="PNG")
    res = client.post(
        "/api/v1/detect/image",
        files={"file": ("sample.png", buf.getvalue(), "image/png")},
        data={"conf": "0.30", "classes": "car"},
    )
    assert res.status_code == 503
    assert "HF_TOKEN" in res.json()["detail"]


def test_csv_export_streams_valid_csv():
    payload = {
        "detections": [
            {"class_id": 0, "label": "car", "confidence": 0.89, "x1": 10.0, "y1": 20.0, "x2": 100.0, "y2": 120.0}
        ]
    }
    res = client.post("/api/v1/export/csv", json=payload)
    assert res.status_code == 200
    assert "text/csv" in res.headers["content-type"]
    assert "car,0.89,10.0,20.0,100.0,120.0" in res.text
