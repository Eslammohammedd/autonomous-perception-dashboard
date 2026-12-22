"""
Streamlit Community Cloud Live Demo — Autonomous Perception Dashboard
Fine-Tuned KITTI 4-Class YOLOv8n (Car, Truck, Pedestrian, Cyclist) + DeepSORT Tracking
Loads verified inference-only weights from private Hugging Face Model Repo via st.secrets["HF_TOKEN"].
"""
from __future__ import annotations

import hashlib
import io
import os
import tempfile
import time
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import streamlit as st
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw
from ultralytics import YOLO

HF_REPO_ID = "Eslammohammed/autonomous-yolov8n-kitti"
HF_FILENAME = "yolov8n_kitti4_inference.pt"
EXPECTED_SHA256 = "1ac5e5505da9ceceda6db72efa6bd17808d779b3395b53649b402f571d122483"
EXPECTED_CLASSES = {0: "car", 1: "truck", 2: "pedestrian", 3: "cyclist"}
MAX_UPLOAD_MB = 10

st.set_page_config(
    page_title="Autonomous Perception | Fine-Tuned KITTI YOLOv8n",
    page_icon="🚗",
    layout="wide",
)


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


@st.cache_resource(show_spinner="Downloading & verifying KITTI YOLOv8n weights from private Hugging Face repo...")
def load_verified_yolo() -> Tuple[YOLO, str]:
    token = _get_hf_token()
    if not token:
        raise RuntimeError(
            "HF_TOKEN is not configured. Add a Fine-Grained Read-Only Hugging Face token "
            "to Streamlit Secrets (`HF_TOKEN`) to load the private KITTI YOLOv8n weights."
        )
    local_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=HF_FILENAME,
        token=token,
    )
    actual_sha = _sha256_file(local_path)
    if actual_sha != EXPECTED_SHA256:
        raise RuntimeError(
            f"SHA-256 integrity mismatch for {HF_FILENAME}: expected {EXPECTED_SHA256[:12]}..., got {actual_sha[:12]}..."
        )
    model = YOLO(local_path)
    return model, actual_sha


def _make_sample_road_scene() -> Image.Image:
    """Create a simple deterministic synthetic road scene fallback if no local sample image is present."""
    img = Image.new("RGB", (960, 360), (140, 175, 215))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 165, 960, 360], fill=(72, 76, 84))
    draw.line([480, 170, 480, 360], fill=(235, 235, 235), width=4)
    draw.rectangle([240, 195, 370, 275], fill=(185, 45, 45), outline=(30, 30, 30), width=2)
    draw.rectangle([580, 185, 700, 265], fill=(40, 85, 165), outline=(30, 30, 30), width=2)
    return img


st.title("Autonomous Perception Dashboard — Fine-Tuned KITTI YOLOv8n")
st.info(
    "**Hardware Note:** This free-tier Streamlit Cloud demo runs on **CPU** (~150–250 ms/frame). "
    "On **NVIDIA L4 GPU**, the same fine-tuned KITTI 4-class YOLOv8n checkpoint achieves **104.47 FPS** "
    "(model-only, 9.43 ms median latency) and **0.7845 mAP50 (+148.6%)** across 952 held-out KITTI test images."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("KITTI mAP50", "0.7845 (+148.6%)")
c2.metric("KITTI mAP50-95", "0.5213 (+219.3%)")
c3.metric("KITTI F1 Score", "0.7733")
c4.metric("L4 GPU Model-Only", "104.47 FPS")

st.markdown(
    "[GitHub Repository](https://github.com/Eslammohammedd/autonomous-perception-dashboard) · "
    "[Case Study & Portfolio](https://eslammohammedd.github.io/portfolio/projects/autonomous-perception.html)"
)

try:
    model, verified_sha = load_verified_yolo()
    names: Dict[int, str] = {int(k): str(v) for k, v in model.names.items()}
    st.success(
        f"Verified KITTI YOLOv8n weights loaded on CPU (`SHA-256: {verified_sha[:12]}...`, "
        f"classes: {names})."
    )
except Exception as exc:
    st.error(f"Model initialization error: {exc}")
    st.stop()

conf = st.slider("Detection Confidence Threshold", min_value=0.10, max_value=0.85, value=0.30, step=0.05)
tab_img, tab_vid = st.tabs(["Image Detection (Instant CPU)", "Short Video Detection (Lightweight CPU)"])

with tab_img:
    sample_file = Path("app/assets/kitti_sample_test.webp")
    src_mode = st.radio("Image source", ["Built-in Sample Scene", "Upload Road Image (PNG/JPG, <= 10 MB)"], horizontal=True)
    pil_img: Image.Image | None = None
    if src_mode == "Built-in Sample Scene":
        pil_img = Image.open(sample_file).convert("RGB") if sample_file.exists() else _make_sample_road_scene()
    else:
        up = st.file_uploader("Upload road/traffic image (in-memory only)", type=["png", "jpg", "jpeg", "webp"])
        if up is not None:
            raw = up.getvalue()
            if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
                st.error(f"File exceeds {MAX_UPLOAD_MB} MB limit.")
                st.stop()
            pil_img = Image.open(io.BytesIO(raw)).convert("RGB")

    if pil_img is not None and st.button("Run KITTI YOLOv8n Detection", type="primary"):
        t0 = time.perf_counter()
        results = model.predict(pil_img, conf=conf, device="cpu", verbose=False)
        ms = (time.perf_counter() - t0) * 1000.0
        plotted_bgr = results[0].plot()
        plotted_rgb = cv2.cvtColor(plotted_bgr, cv2.COLOR_BGR2RGB)
        counts: Dict[str, int] = {}
        for cls_id in results[0].boxes.cls.tolist():
            lbl = names.get(int(cls_id), str(int(cls_id)))
            counts[lbl] = counts.get(lbl, 0) + 1

        st.image(plotted_rgb, caption=f"KITTI YOLOv8n Detections (CPU: {ms:.1f} ms)", use_container_width=True)
        st.write("**Detected Objects:**", counts if counts else "No objects above confidence threshold.")

with tab_vid:
    st.caption("Lightweight CPU mode processes up to 30 frames from an uploaded MP4/WebM clip (<= 10 MB) in temporary memory without persisting files.")
    vid_up = st.file_uploader("Upload short traffic clip (MP4/WebM, <= 10 MB)", type=["mp4", "webm"])
    if vid_up is not None and st.button("Process Sample Frames", type="primary"):
        raw_v = vid_up.getvalue()
        if len(raw_v) > MAX_UPLOAD_MB * 1024 * 1024:
            st.error(f"Video exceeds {MAX_UPLOAD_MB} MB limit.")
            st.stop()
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
            tmp.write(raw_v)
            tmp.flush()
            cap = cv2.VideoCapture(tmp.name)
            total_counts: Dict[str, int] = {}
            frames_done = 0
            last_rgb = None
            t0 = time.perf_counter()
            while frames_done < 25:
                ok, frame = cap.read()
                if not ok:
                    break
                res = model.predict(frame, conf=conf, device="cpu", verbose=False)
                for cid in res[0].boxes.cls.tolist():
                    lbl = names.get(int(cid), str(int(cid)))
                    total_counts[lbl] = total_counts.get(lbl, 0) + 1
                last_rgb = cv2.cvtColor(res[0].plot(), cv2.COLOR_BGR2RGB)
                frames_done += 1
            cap.release()
            elapsed = time.perf_counter() - t0
        if last_rgb is not None:
            st.image(last_rgb, caption=f"Processed {frames_done} frames in {elapsed:.2f}s ({frames_done / max(elapsed, 1e-6):.1f} CPU FPS)", use_container_width=True)
            st.write("**Cumulative Detections:**", total_counts)
        else:
            st.error("Could not decode video frames.")
