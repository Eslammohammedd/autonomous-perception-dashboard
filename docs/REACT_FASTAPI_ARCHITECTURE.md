# Experimental Architecture Proposal: React + TypeScript + FastAPI

This document outlines a decoupled production architecture for **Autonomous Perception Dashboard** without replacing the existing Streamlit deployment.

## 1. Architecture Overview
- **Backend (`FastAPI` + `Uvicorn`):**
  - Reuses the existing framework-independent modules `src/perception_pipeline.py` and `src/tracker.py`.
  - Exposes typed endpoints:
    - `GET /api/v1/health` — checkpoint SHA-256 status, active device (`cpu` / `cuda`), class map.
    - `POST /api/v1/detect/image` — multipart image upload (<= 10 MB), returns clamped `Detection[]`, measured latency, class counts, and base64/PNG annotated overlay.
    - `POST /api/v1/export/csv` — streams RFC-4180 CSV directly from `detections_to_csv_rows()`.
- **Frontend (`React 19` + `TypeScript` + `Vite` + `HTML5 Canvas`):**
  - Renders crisp client-side SVG/Canvas bounding boxes so toggling confidence threshold or KITTI 4-class filters updates overlays in **< 1 ms** without re-running backend inference!
  - Dedicated dark telemetry layout prioritizing the full-width perception canvas, live latency readout, and historical NVIDIA L4 benchmark drawer.

## 2. Deployment & Cost Constraints
- Free-tier static frontend hosting (GitHub Pages / Cloudflare Pages) + CPU container backend (Hugging Face Spaces Docker / Render free tier).
- Private YOLOv8n weights remain secured via read-only `HF_TOKEN` environment secret on the backend only (never exposed to browser JavaScript).
