"""
multi_perception.py — Optional Roboflow Multi-Perception Stack.

Combines:
1. Object Detection (Cars, Pedestrians, etc.) -> Project 'autonomous-driving-phuzv/1'
2. Semantic Segmentation (Drivable Road Area) -> Project 'autonomous-driving-2kvox/2'
3. Real-time Visualization

Optional integration powered by the Roboflow Inference API.
The core local YOLOv8 + DeepSORT KITTI perception pipeline runs without this module
and does not require ROBOFLOW_API_KEY.
"""

import os
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

try:
    from roboflow import Roboflow
except ImportError:  # pragma: no cover - optional dependency
    Roboflow = None

# Add root to sys path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config

# ─────────────────────────────────────────────────────────────
# CONFIGURATION (Environment Variables Only — No Hardcoded Keys)
# ─────────────────────────────────────────────────────────────
ROBOFLOW_API_KEY_ENV = "ROBOFLOW_API_KEY"

# Project IDs
DETECTION_PROJECT = "autonomous-driving-phuzv"
DETECTION_VERSION = 1
SEGMENTATION_PROJECT = "autonomous-driving-2kvox"
SEGMENTATION_VERSION = 2


def _redact_secret(message: str, secret: Optional[str]) -> str:
    """Remove any accidental secret occurrence from error messages."""
    if not secret:
        return message
    return message.replace(secret, "[REDACTED]")


def get_roboflow_api_key(api_key: Optional[str] = None) -> str:
    """Load the Roboflow API key safely from an explicit argument or ROBOFLOW_API_KEY."""
    resolved = (api_key if api_key is not None else os.environ.get(ROBOFLOW_API_KEY_ENV, "")).strip()
    if not resolved:
        raise ValueError(
            f"Missing required environment variable '{ROBOFLOW_API_KEY_ENV}'. "
            "Set ROBOFLOW_API_KEY in your local environment or .env file to use the "
            "optional Roboflow Multi-Perception stack. Local YOLOv8 KITTI inference "
            "works without this key."
        )
    return resolved


class MultiPerceptionStack:
    def __init__(self, api_key: Optional[str] = None):
        if Roboflow is None:
            raise ImportError(
                "The optional 'roboflow' package is not installed. "
                "Install it with 'pip install roboflow' to use MultiPerceptionStack."
            )

        resolved_key = get_roboflow_api_key(api_key)
        print("[System] Initializing Multi-Perception Stack...")
        try:
            self.rf = Roboflow(api_key=resolved_key)

            # Initialize Detection Model
            print(f"[System] Loading Detection Model: {DETECTION_PROJECT}...")
            self.det_project = self.rf.workspace().project(DETECTION_PROJECT)
            self.det_model = self.det_project.version(DETECTION_VERSION).model

            # Initialize Segmentation Model
            print(f"[System] Loading Segmentation Model: {SEGMENTATION_PROJECT}...")
            self.seg_project = self.rf.workspace().project(SEGMENTATION_PROJECT)
            self.seg_model = self.seg_project.version(SEGMENTATION_VERSION).model
        except Exception as exc:
            safe_msg = _redact_secret(str(exc), resolved_key)
            raise RuntimeError(
                f"Failed to initialize Roboflow MultiPerceptionStack: {safe_msg}"
            ) from None

        print("[System] Stack Ready.")

    def process_frame(self, frame):
        # 1. Get Predictions from both models
        det_results = self.det_model.predict(frame, confidence=40).json()
        seg_results = self.seg_model.predict(frame, confidence=40).json()

        annotated_frame = frame.copy()

        # 2. Draw Segmentation (Road)
        if "predictions" in seg_results:
            overlay = annotated_frame.copy()
            for pred in seg_results["predictions"]:
                if "points" in pred:
                    points = np.array([[p["x"], p["y"]] for p in pred["points"]], np.int32)
                    cv2.fillPoly(overlay, [points], (0, 255, 0))
            cv2.addWeighted(overlay, 0.3, annotated_frame, 0.7, 0, annotated_frame)

        # 3. Draw Detection (Boxes)
        if "predictions" in det_results:
            for pred in det_results["predictions"]:
                x, y = int(pred["x"]), int(pred["y"])
                w, h = int(pred["width"]), int(pred["height"])
                label = pred["class"]
                conf = pred["confidence"]

                x1, y1 = int(x - w / 2), int(y - h / 2)
                x2, y2 = int(x + w / 2), int(y + h / 2)

                color = (0, 200, 255) if label == "Cars" else (255, 80, 80)
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)

                txt = f"{label} {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(annotated_frame, (x1, y1 - th - 5), (x1 + tw, y1), color, -1)
                cv2.putText(annotated_frame, txt, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        return annotated_frame


def run_demo(video_path):
    stack = MultiPerceptionStack()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    print("Starting Live Perception... Press 'q' to stop.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        processed = stack.process_frame(frame)
        cv2.imshow("Multi-Perception: Road + Objects", processed)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    yt_video = str(config.DATA_DIR / "demo" / "youtube_traffic.mp4")
    test_video = str(config.DATA_DIR / "demo" / "test_traffic.mp4")

    if Path(yt_video).exists():
        print(f"Running on YouTube sample: {yt_video}")
        run_demo(yt_video)
    elif Path(test_video).exists():
        print(f"Running on local sample: {test_video}")
        run_demo(test_video)
    else:
        print("Error: No sample videos found in data/demo/.")
        print("Please run download_youtube.py first.")
