"""
Autonomous Perception Dashboard — ADAS Computer Vision Console (UI Redesign v2)
Fine-Tuned KITTI 4-Class YOLOv8n (Car, Truck, Pedestrian, Cyclist).

Delegates frame validation, KITTI 4-class filtering, bounding-box clamping,
telemetry summarization, and CSV row export directly to ``src.perception_pipeline``.
Clearly separates live CPU measurements from historical NVIDIA L4 GPU benchmarks.
"""
from __future__ import annotations

import hashlib
import io
import os
import tempfile
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw

from src.perception_pipeline import (
    KITTI_4_CLASS_MAP,
    Detection,
    detections_to_csv_rows,
    filter_and_format_detections,
    summarize_detections,
    validate_frame,
)

HF_REPO_ID = "Eslammohammed/autonomous-yolov8n-kitti"
HF_FILENAME = "yolov8n_kitti4_inference.pt"
EXPECTED_SHA256 = "1ac5e5505da9ceceda6db72efa6bd17808d779b3395b53649b402f571d122483"
MAX_UPLOAD_MB = 10

st.set_page_config(
    page_title="Autonomous Perception | KITTI YOLOv8n Console",
    layout="wide",
)

ADAS_CSS = """
<style>
  .stApp { background-color: #0B1120; color: #F8FAFC; }
  h1, h2, h3 { color: #F8FAFC !important; font-family: 'Segoe UI', system-ui, sans-serif; letter-spacing: -0.02em; }
  p, li, label, span { color: #CBD5E1; }
  div[data-testid="stMetric"] {
    background: #111827;
    border: 1px solid #1F2937;
    border-top: 3px solid #06B6D4;
    border-radius: 8px;
    padding: 12px 14px;
  }
  div[data-testid="stMetricValue"] { color: #F8FAFC !important; font-weight: 700; }
  div[data-testid="stMetricLabel"] { color: #94A3B8 !important; font-weight: 600; }
  .adas-note {
    background: #111827;
    border: 1px solid #1F2937;
    border-left: 4px solid #06B6D4;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 14px;
  }
  .stButton > button[kind="primary"] {
    background-color: #0891B2;
    border-color: #0891B2;
    color: #FFFFFF !important;
    font-weight: 600;
  }
  .stButton > button[kind="primary"] * { color: #FFFFFF !important; }
  div[data-testid="stAlert"] {
    background-color: #1E293B !important;
    border: 1px solid #334155 !important;
    border-left: 4px solid #38BDF8 !important;
  }
  div[data-testid="stAlert"] p, div[data-testid="stAlert"] span, div[data-testid="stAlert"] strong, div[data-testid="stAlert"] code {
    color: #0F172A !important;
  }
</style>
"""


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _get_hf_token() -> str | None:
    try:
        if "HF_TOKEN" in st.secrets:
            return str(st.secrets["HF_TOKEN"]).strip()
    except Exception:
        pass
    token = os.environ.get("HF_TOKEN", "").strip()
    return token or None


@st.cache_resource(show_spinner="Downloading and verifying KITTI YOLOv8n weights...")
def load_verified_yolo() -> Tuple[object, str]:
    from ultralytics import YOLO

    token = _get_hf_token()
    if not token:
        raise RuntimeError("HF_TOKEN is not configured.")
    local_path = hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME, token=token)
    actual_sha = _sha256_file(local_path)
    if actual_sha != EXPECTED_SHA256:
        raise RuntimeError("SHA-256 integrity mismatch for KITTI YOLOv8n checkpoint.")
    return YOLO(local_path), actual_sha


def make_sample_road_scene() -> Image.Image:
    """Create a deterministic synthetic road scene fallback if no local sample image is present."""
    img = Image.new("RGB", (960, 360), (140, 175, 215))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 165, 960, 360], fill=(72, 76, 84))
    draw.line([480, 170, 480, 360], fill=(235, 235, 235), width=4)
    draw.rectangle([240, 195, 370, 275], fill=(185, 45, 45), outline=(30, 30, 30), width=2)
    draw.rectangle([580, 185, 700, 265], fill=(40, 85, 165), outline=(30, 30, 30), width=2)
    return img


def extract_pipeline_detections(
    yolo_result, frame_rgb: np.ndarray, conf_threshold: float, allowed_classes: List[str]
) -> List[Detection]:
    """Convert raw Ultralytics boxes into validated, clamped ``src.perception_pipeline.Detection`` objects."""
    height, width = validate_frame(frame_rgb)
    raw_boxes = []
    if yolo_result.boxes is not None and len(yolo_result.boxes) > 0:
        cls_list = yolo_result.boxes.cls.tolist()
        conf_list = yolo_result.boxes.conf.tolist()
        xyxy_list = yolo_result.boxes.xyxy.tolist()
        for cid, cf, (x1, y1, x2, y2) in zip(cls_list, conf_list, xyxy_list):
            raw_boxes.append((int(cid), float(cf), float(x1), float(y1), float(x2), float(y2)))
    return filter_and_format_detections(
        raw_boxes,
        frame_shape=(height, width),
        conf_threshold=conf_threshold,
        allowed_classes=allowed_classes,
    )


def render_app() -> None:
    st.markdown(ADAS_CSS, unsafe_allow_html=True)

    st.title("Autonomous Perception Dashboard — Fine-Tuned KITTI YOLOv8n")
    st.markdown(
        '<div class="adas-note">'
        "<strong>Runtime vs. Historical Benchmark Distinction:</strong> "
        "Live web inference executes on <strong>CPU</strong> (~150–250 ms/frame). "
        "Historical <strong>NVIDIA L4 GPU</strong> evaluation on 952 held-out KITTI test images achieved "
        "<strong>104.47 FPS</strong> (9.43 ms median model latency) and <strong>0.7845 mAP@50</strong> (+148.6% over baseline)."
        "</div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("KITTI mAP@50 (Held-Out)", "0.7845 (+148.6%)")
    c2.metric("KITTI mAP@50-95", "0.5213 (+219.3%)")
    c3.metric("KITTI F1 Score", "0.7733")
    c4.metric("Historical L4 GPU Speed", "104.47 FPS")

    model = None
    try:
        model, verified_sha = load_verified_yolo()
        st.success(f"Verified KITTI YOLOv8n checkpoint loaded on CPU (SHA-256: `{verified_sha[:12]}...`).")
    except Exception:
        st.error(
            "Model weights are not configured in this session. Configure a valid read-only "
            "`HF_TOKEN` in Streamlit Secrets to enable live KITTI YOLOv8n detection."
        )
        st.info(
            "Detection is disabled until verified KITTI YOLOv8n weights are loaded (no fake bounding boxes or fabricated FPS are rendered). "
            "Controls, class filters, and input validation remain inspectable below."
        )

    st.divider()
    ctrl1, ctrl2 = st.columns([1, 2], gap="large")
    conf = ctrl1.slider("Detection Confidence Threshold", min_value=0.10, max_value=0.85, value=0.30, step=0.05)
    selected_classes = ctrl2.multiselect(
        "Active KITTI 4-Class Filter",
        options=list(KITTI_4_CLASS_MAP.values()),
        default=list(KITTI_4_CLASS_MAP.values()),
    )

    tab_img, tab_vid, tab_info = st.tabs(["Image Detection (CPU)", "Short Video Clip (CPU)", "Model & Dataset Provenance"])

    with tab_img:
        sample_file = Path("app/assets/kitti_sample_test.webp")
        src_mode = st.radio(
            "Image input source",
            ["Built-in Sample Scene", f"Upload Road Image (<= {MAX_UPLOAD_MB} MB)"],
            horizontal=True,
        )
        pil_img: Image.Image | None = None
        if src_mode == "Built-in Sample Scene":
            pil_img = Image.open(sample_file).convert("RGB") if sample_file.exists() else make_sample_road_scene()
        else:
            up = st.file_uploader("Upload road/traffic image (in-memory only)", type=["png", "jpg", "jpeg", "webp"])
            if up is not None:
                raw = up.getvalue()
                if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
                    st.error(f"File exceeds {MAX_UPLOAD_MB} MB limit.")
                else:
                    try:
                        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
                    except Exception:
                        st.error("Unreadable or corrupted image file.")

        if pil_img is not None:
            st.image(pil_img, caption="Validated Road Scene Preview", use_container_width=True)

        if st.button("Run KITTI YOLOv8n Detection", type="primary", disabled=(model is None or pil_img is None)):
            assert model is not None and pil_img is not None
            frame_rgb = np.asarray(pil_img, dtype=np.uint8)
            t0 = time.perf_counter()
            results = model.predict(pil_img, conf=conf, device="cpu", verbose=False)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            detections = extract_pipeline_detections(results[0], frame_rgb, conf, selected_classes)
            summary = summarize_detections(detections, latency_ms)

            plotted_rgb = cv2.cvtColor(results[0].plot(), cv2.COLOR_BGR2RGB)
            st.image(
                plotted_rgb,
                caption=f"Live CPU Detection ({summary['total_objects']} objects · {summary['latency_ms']} ms · {summary['estimated_fps']} CPU FPS)",
                use_container_width=True,
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Detected Objects", str(summary["total_objects"]))
            m2.metric("Measured CPU Latency", f"{summary['latency_ms']} ms")
            m3.metric("Measured CPU Throughput", f"{summary['estimated_fps']} FPS")

            counts_df = pd.DataFrame(
                {"Class": list(summary["class_counts"].keys()), "Count": list(summary["class_counts"].values())}
            ).set_index("Class")
            st.bar_chart(counts_df)

            rows = detections_to_csv_rows(detections)
            if rows:
                det_df = pd.DataFrame(rows)
                st.dataframe(det_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download Detections CSV",
                    data=det_df.to_csv(index=False).encode("utf-8"),
                    file_name="kitti_detections.csv",
                    mime="text/csv",
                )
            else:
                st.info("No objects passed the active confidence and class filters.")

    with tab_vid:
        st.caption(f"Processes up to 25 frames from an uploaded MP4/WebM clip (<= {MAX_UPLOAD_MB} MB) in temporary memory.")
        vid_up = st.file_uploader("Upload short traffic clip (MP4/WebM)", type=["mp4", "webm"])
        if st.button("Process Sample Frames", type="primary", disabled=(model is None or vid_up is None)):
            assert model is not None and vid_up is not None
            raw_v = vid_up.getvalue()
            if len(raw_v) > MAX_UPLOAD_MB * 1024 * 1024:
                st.error(f"Video exceeds {MAX_UPLOAD_MB} MB limit.")
            else:
                with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
                    tmp.write(raw_v)
                    tmp.flush()
                    cap = cv2.VideoCapture(tmp.name)
                    all_detections: List[Detection] = []
                    frames_done = 0
                    last_rgb = None
                    t0 = time.perf_counter()
                    while frames_done < 25:
                        ok, frame_bgr = cap.read()
                        if not ok:
                            break
                        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                        res = model.predict(frame_bgr, conf=conf, device="cpu", verbose=False)
                        all_detections.extend(extract_pipeline_detections(res[0], frame_rgb, conf, selected_classes))
                        last_rgb = cv2.cvtColor(res[0].plot(), cv2.COLOR_BGR2RGB)
                        frames_done += 1
                    cap.release()
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if last_rgb is not None:
                    summary = summarize_detections(all_detections, elapsed_ms / max(frames_done, 1))
                    st.image(last_rgb, caption=f"Processed {frames_done} frames ({summary['estimated_fps']} CPU FPS)", use_container_width=True)
                    st.write("**Cumulative Validated Detections:**", summary["class_counts"])
                else:
                    st.error("Could not decode video frames.")

    with tab_info:
        st.markdown(
            "- **Dataset:** KITTI 2D Object Detection (CC BY-NC-SA 3.0), 6,354 images split into 4,447 train / 955 validation / 952 held-out test.\n"
            "- **Classes:** `0: car`, `1: truck`, `2: pedestrian`, `3: cyclist`.\n"
            "- **Tracking:** DeepSORT multi-object tracker is implemented in `src/tracker.py` for offline video pipelines.\n"
            "- **Links:** [GitHub Repository](https://github.com/Eslammohammedd/autonomous-perception-dashboard) | "
            "[Case Study](https://eslammohammedd.github.io/portfolio/projects/autonomous-perception.html)"
        )


if __name__ == "__main__":
    render_app()
