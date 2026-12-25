"""Experimental FastAPI backend for Autonomous Perception Dashboard.

Reuses ``src.perception_pipeline`` for frame validation, bounding-box clamping,
KITTI 4-class filtering, telemetry summary, and CSV export. Never fabricates live
model predictions when verified weights are unavailable.
"""
from __future__ import annotations

import csv
import io
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from src.perception_pipeline import (
    KITTI_4_CLASS_MAP,
    Detection,
    detections_to_csv_rows,
    filter_and_format_detections,
    summarize_detections,
    validate_frame,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

HISTORICAL_BENCHMARKS = {
    "eval_952_images": {"mAP50": 0.7845, "mAP50_95": 0.5213, "f1": 0.7733, "l4_gpu_fps": 104.47},
    "video_1000_frames_l4": {"detection_only_fps": 102.61, "with_deepsort_fps": 39.60},
}


class DetectionSchema(BaseModel):
    class_id: int
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class HealthResponse(BaseModel):
    status: str
    weights_available: bool
    device: str
    classes: Dict[int, str]
    historical_benchmarks: Dict[str, Dict[str, float]]


class DetectionResponse(BaseModel):
    mode: str
    disclaimer: str
    frame_width: int
    frame_height: int
    total_objects: int
    average_confidence: float
    latency_ms: float
    estimated_fps: float
    class_counts: Dict[str, int]
    detections: List[DetectionSchema]


class CsvExportRequest(BaseModel):
    detections: List[DetectionSchema] = Field(default_factory=list)


app = FastAPI(title="Autonomous Perception Experimental API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://127.0.0.1:8000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _weights_configured() -> bool:
    return bool(os.environ.get("HF_TOKEN", "").strip())


@app.get("/api/v1/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        weights_available=_weights_configured(),
        device="cpu",
        classes=KITTI_4_CLASS_MAP,
        historical_benchmarks=HISTORICAL_BENCHMARKS,
    )


@app.get("/api/v1/example/historical", response_model=DetectionResponse)
def historical_precomputed_example(conf: float = 0.30, classes: Optional[str] = None) -> DetectionResponse:
    """Return a clearly labelled historical GPU example (never presented as live inference)."""
    allowed = [c.strip().lower() for c in classes.split(",") if c.strip()] if classes else list(KITTI_4_CLASS_MAP.values())
    # Precomputed sample boxes from KITTI held-out frame (1242x375)
    raw_historical = [
        (0, 0.89, 442.0, 178.0, 528.0, 244.0),
        (0, 0.76, 560.0, 184.0, 618.0, 228.0),
        (1, 0.68, 120.0, 145.0, 295.0, 252.0),
        (2, 0.72, 810.0, 172.0, 845.0, 258.0),
        (3, 0.64, 920.0, 176.0, 972.0, 256.0),
    ]
    dets = filter_and_format_detections(raw_historical, frame_shape=(375, 1242), conf_threshold=conf, allowed_classes=allowed)
    summary = summarize_detections(dets, latency_ms=9.43)
    avg_conf = round(float(np.mean([d.confidence for d in dets])), 4) if dets else 0.0
    return DetectionResponse(
        mode="historical_precomputed",
        disclaimer="Precomputed Example — Historical NVIDIA L4 GPU Inference (not generated during this live session).",
        frame_width=1242,
        frame_height=375,
        total_objects=summary["total_objects"],
        average_confidence=avg_conf,
        latency_ms=9.43,
        estimated_fps=104.47,
        class_counts=summary["class_counts"],
        detections=[DetectionSchema(**row) for row in detections_to_csv_rows(dets)],
    )


@app.post("/api/v1/detect/image", response_model=DetectionResponse)
async def detect_image(
    file: UploadFile = File(...),
    conf: float = Form(0.30),
    classes: str = Form("car,truck,pedestrian,cyclist"),
) -> DetectionResponse:
    raw = await file.read()
    if not raw or len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="Image must be non-empty and <= 10 MB.")
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        frame_rgb = np.asarray(img, dtype=np.uint8)
        validate_frame(frame_rgb)
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    if not _weights_configured():
        raise HTTPException(
            status_code=503,
            detail="Live inference unavailable: HF_TOKEN is not configured. Use historical example mode or configure read-only HF_TOKEN.",
        )

    raise HTTPException(status_code=503, detail="Model runtime weights must be downloaded via HF_TOKEN before live CPU detection.")


@app.post("/api/v1/export/csv")
def export_csv(payload: CsvExportRequest) -> Response:
    dets = [Detection(**d.model_dump()) for d in payload.detections]
    rows = detections_to_csv_rows(dets)
    buf = io.StringIO()
    fieldnames = ["class_id", "label", "confidence", "x1", "y1", "x2", "y2"]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="kitti_detections.csv"'},
    )


if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
