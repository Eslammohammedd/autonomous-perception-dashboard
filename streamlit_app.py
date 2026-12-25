"""
Autonomous Perception Dashboard — Flagship Computer Vision Workspace.

Modular entry point delegating frame validation, KITTI 4-class filtering,
bounding-box clamping, and telemetry export to ``src.perception_pipeline``.
Strictly separates live CPU inference latency from historical NVIDIA L4 GPU benchmarks.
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
    render_detections_on_frame,
    summarize_detections,
    validate_frame,
)
from ui.styles import ADAS_CSS

HF_REPO_ID = "Eslammohammed/autonomous-yolov8n-kitti"
HF_FILENAME = "yolov8n_kitti4_inference.pt"
EXPECTED_SHA256 = "1ac5e5505da9ceceda6db72efa6bd17808d779b3395b53649b402f571d122483"
MAX_UPLOAD_MB = 10

st.set_page_config(page_title="Autonomous Perception | KITTI YOLOv8n", layout="wide")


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


@st.cache_resource(show_spinner="Verifying KITTI YOLOv8n checkpoint...")
def load_verified_yolo() -> Tuple[object, str]:
    from ultralytics import YOLO

    token = _get_hf_token()
    if not token:
        raise RuntimeError("HF_TOKEN is not configured.")
    local_path = hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME, token=token)
    actual_sha = _sha256_file(local_path)
    if actual_sha != EXPECTED_SHA256:
        raise RuntimeError("SHA-256 mismatch for KITTI YOLOv8n checkpoint.")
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
        for cid, cf, (x1, y1, x2, y2) in zip(
            yolo_result.boxes.cls.tolist(),
            yolo_result.boxes.conf.tolist(),
            yolo_result.boxes.xyxy.tolist(),
        ):
            raw_boxes.append((int(cid), float(cf), float(x1), float(y1), float(x2), float(y2)))
    return filter_and_format_detections(
        raw_boxes,
        frame_shape=(height, width),
        conf_threshold=conf_threshold,
        allowed_classes=allowed_classes,
    )


def render_app() -> None:
    st.markdown(ADAS_CSS, unsafe_allow_html=True)

    model = None
    verified_sha = ""
    try:
        model, verified_sha = load_verified_yolo()
    except Exception:
        model = None

    pill = (
        f'<span class="adas-pill adas-pill-ok">YOLOv8n Active ({verified_sha[:8]})</span>'
        if model is not None
        else '<span class="adas-pill adas-pill-off">Weights Unavailable (HF_TOKEN Required)</span>'
    )

    st.title("Autonomous Perception Dashboard")
    st.markdown(
        f'<div class="adas-header">'
        f'<div><h2>KITTI 4-Class Perception Console</h2>'
        f'<p>Live CPU latency is measured per run (never substituted with historical NVIDIA L4 GPU benchmarks).</p></div>'
        f"{pill}</div>",
        unsafe_allow_html=True,
    )

    tab_img, tab_vid, tab_bench = st.tabs(["Image Canvas (CPU)", "Short Video (CPU)", "Historical L4 Benchmarks & DeepSORT"])

    ctrl1, ctrl2 = st.columns([1, 2], gap="large")
    conf = ctrl1.slider("Confidence Threshold", min_value=0.10, max_value=0.85, value=0.30, step=0.05)
    selected_classes = ctrl2.multiselect(
        "KITTI 4-Class Filter",
        options=list(KITTI_4_CLASS_MAP.values()),
        default=list(KITTI_4_CLASS_MAP.values()),
    )

    with tab_img:
        if model is None:
            st.error(
                "Verified KITTI YOLOv8n weights are not active in this session. Configure read-only `HF_TOKEN` "
                "in Streamlit Secrets to run live detection. No fake bounding boxes or fabricated latency are displayed."
            )

        src_mode = st.radio(
            "Input Source",
            ["Clean Unannotated Synthetic Road Scene", f"Upload Road Image (<= {MAX_UPLOAD_MB} MB)"],
            horizontal=True,
        )
        pil_img: Image.Image | None = None
        if src_mode == "Clean Unannotated Synthetic Road Scene":
            pil_img = make_sample_road_scene()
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
            st.image(pil_img, caption=f"Input Canvas ({pil_img.size[0]}×{pil_img.size[1]} RGB)", use_container_width=True)

        if st.button("Run KITTI YOLOv8n Detection", type="primary", disabled=(model is None or pil_img is None)):
            assert model is not None and pil_img is not None
            frame_rgb = np.asarray(pil_img, dtype=np.uint8)
            t0 = time.perf_counter()
            results = model.predict(pil_img, conf=conf, device="cpu", verbose=False)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            detections = extract_pipeline_detections(results[0], frame_rgb, conf, selected_classes)
            summary = summarize_detections(detections, latency_ms)
            avg_conf = float(np.mean([d.confidence for d in detections])) if detections else 0.0

            plotted_rgb, rendered_count = render_detections_on_frame(frame_rgb, detections)
            st.image(plotted_rgb, caption=f"Annotated Canvas ({rendered_count} filtered detections)", use_container_width=True)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Detections", str(summary["total_objects"]))
            m2.metric("Avg Confidence", f"{avg_conf * 100:.1f}%")
            m3.metric("Measured CPU Latency", f"{summary['latency_ms']} ms")
            m4.metric("Measured CPU FPS", f"{summary['estimated_fps']}")

            counts_df = pd.DataFrame(
                {"Class": list(summary["class_counts"].keys()), "Count": list(summary["class_counts"].values())}
            ).set_index("Class")
            st.bar_chart(counts_df)

            rows = detections_to_csv_rows(detections)
            if rows:
                det_df = pd.DataFrame(rows)
                st.dataframe(det_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "Export Detections CSV",
                    data=det_df.to_csv(index=False).encode("utf-8"),
                    file_name="kitti_detections.csv",
                    mime="text/csv",
                )
            else:
                st.info("No detections matched the active confidence and class filters.")

    with tab_vid:
        st.caption(
            f"Processes up to 25 frames on CPU (<= {MAX_UPLOAD_MB} MB MP4/WebM). "
            "Note: This lightweight web tab runs per-frame detection; full DeepSORT multi-object tracking runs via `src/tracker.py` in the offline video pipeline."
        )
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
                        frame_dets = extract_pipeline_detections(res[0], frame_rgb, conf, selected_classes)
                        all_detections.extend(frame_dets)
                        last_rgb, _ = render_detections_on_frame(frame_rgb, frame_dets)
                        frames_done += 1
                    cap.release()
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if last_rgb is not None:
                    summary = summarize_detections(all_detections, elapsed_ms / max(frames_done, 1))
                    st.image(last_rgb, caption=f"{frames_done} frames processed ({summary['estimated_fps']} measured CPU FPS)", use_container_width=True)
                    st.write("**Cumulative Validated Detections:**", summary["class_counts"])
                else:
                    st.error("Could not decode video frames.")

    with tab_bench:
        st.subheader("Historical NVIDIA L4 GPU Benchmarks (Separate from Live CPU Demo)")
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("952-Image KITTI mAP@50", "0.7845 (+148.6%)")
        b2.metric("952-Image Eval Speed (L4)", "104.47 FPS")
        b3.metric("1,000-Frame Video (Det Only)", "102.61 FPS")
        b4.metric("1,000-Frame Video (+DeepSORT)", "39.60 FPS")
        st.markdown(
            "- **Dataset Split (KITTI 2D, CC BY-NC-SA 3.0):** 6,354 total images -> 4,447 train / 955 validation / 952 held-out test (`mAP@50-95 = 0.5213`, `F1 = 0.7733`).\n"
            "- **DeepSORT Tracking Scope:** Implemented and unit-tested in `src/tracker.py` (`8/8` tracker tests) and benchmarked at `39.60 FPS` on 1,000 frames on NVIDIA L4 GPU.\n"
            "- **Experimental Frontend Architecture Proposal:** See `docs/REACT_FASTAPI_ARCHITECTURE.md` for the decoupled React + TypeScript + FastAPI blueprint.\n"
            "- **Links:** [GitHub](https://github.com/Eslammohammedd/autonomous-perception-dashboard) | "
            "[Case Study](https://eslammohammedd.github.io/portfolio/projects/autonomous-perception.html)"
        )
        hist_example = Path("app/assets/kitti_sample_test.webp")
        if hist_example.exists():
            st.subheader("Precomputed Example — Historical GPU Inference")
            st.caption("Static historical output captured during NVIDIA L4 KITTI evaluation (not generated during this live session).")
            st.image(str(hist_example), caption="Precomputed Example — Historical GPU Inference (KITTI Held-Out Frame)", use_container_width=True)


if __name__ == "__main__":
    render_app()
