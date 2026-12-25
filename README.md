<div align="center">
  <img src="https://img.icons8.com/fluency/96/artificial-intelligence.png" alt="AI Icon" width="80"/>
  <h1>Autonomous Vehicle Perception Dashboard</h1>
  <p><strong>Traffic Video Detection, Multi-Object Tracking & Analytics Prototype</strong></p>

  <p>
    <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10+-blue.svg" alt="Python Version"/></a>
    <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-PyTorch-EE4C2C.svg" alt="PyTorch"/></a>
    <a href="https://github.com/ultralytics/ultralytics"><img src="https://img.shields.io/badge/YOLO-v8-blueviolet.svg" alt="YOLOv8"/></a>
    <a href="https://streamlit.io/"><img src="https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg" alt="Streamlit"/></a>
    <a href="https://github.com/Eslammohammedd/autonomous-perception-dashboard/actions/workflows/ci.yml"><img src="https://github.com/Eslammohammedd/autonomous-perception-dashboard/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  </p>
</div>

---

## Project Overview

The **Autonomous Vehicle Perception Dashboard** is a computer vision prototype for road-scene video analysis. It combines **YOLOv8** object detection, **DeepSORT** multi-object tracking, **OpenCV** video processing, and a **Streamlit + Plotly** interactive dashboard to inspect traffic scenes, track road users across frames, and export structured analytics.

---

## Screenshots & Demo

### Dashboard & Annotated Perception View
![Autonomous Perception Screenshot](app/assets/av_perception_screenshot.png)

### Live Multi-Object Tracking Demo
![Autonomous Perception Demo GIF](app/assets/av_perception_demo.gif)

---

## Problem Statement

Analyzing raw dashcam or roadside traffic footage manually does not scale. Extracting useful traffic intelligence requires:
1. Detecting road-relevant classes (cars, trucks, buses, motorcycles, bicycles, pedestrians, traffic lights, and stop signs) frame-by-frame.
2. Maintaining consistent object identities across frames under motion and brief occlusions so vehicles are not double-counted.
3. Summarizing frame-level detections into interpretable trends, congestion periods, occupancy heatmaps, and downloadable logs.

---

## Features

- **Multi-Object Detection & Tracking:** Detects road objects with Ultralytics YOLOv8 and assigns persistent IDs across frames using `deep-sort-realtime` (DeepSORT) with automatic CUDA/CPU selection.
- **Live Traffic Counters & Annotated Video Export:** Displays per-class counts, unique vehicle counts, and exports annotated `.mp4` output with bounding boxes, track trails, and overlays.
- **Proximity Warning Heuristic:** Flags large foreground vehicle bounding boxes exceeding 5% of frame area as visual proximity warnings.
- **Night Vision & Privacy Blur (Demo):** Optional OpenCV gamma correction for dark footage and Gaussian blur over detected vehicles/pedestrians.
- **Video Upload & YouTube Ingestion:** Supports local `.mp4` / `.avi` / `.mov` uploads as well as direct YouTube URL downloads via `yt-dlp`.
- **Interactive Analytics & Export:** Builds Pandas DataFrames, Plotly charts (traffic over time, speed trend, class breakdown, density pie chart, spatial occupancy heatmap), and exports CSV logs and JSON summaries.

---

## Technologies

| Domain | Technology |
| :--- | :--- |
| **Object Detection** | Ultralytics YOLOv8 (`ultralytics`) |
| **Multi-Object Tracking** | DeepSORT (`deep-sort-realtime`) |
| **Deep Learning Runtime** | PyTorch & TorchVision (CUDA if available, CPU fallback) |
| **Computer Vision** | OpenCV (`opencv-python-headless`) |
| **Analytics & Charts** | Pandas, NumPy, SciPy, Plotly |
| **Dashboard UI** | Streamlit |
| **Video Ingestion** | `yt-dlp` |
| **Testing** | `pytest` & GitHub Actions CI |

---

## Architecture

```text
Video Input (Local Upload / YouTube via yt-dlp)
    │
    ▼
Optional Preprocessing (OpenCV Gamma Correction / Privacy Blur)
    │
    ▼
YOLOv8 Detection (src/yolo_detector.py)
    │
    ▼
DeepSORT Multi-Object Tracking (src/tracker.py — auto CUDA / CPU)
    │
    ▼
Traffic Analytics & Summaries (src/analytics.py — Pandas)
    │
    ▼
Streamlit Dashboard & Plotly Visualizations (app/dashboard.py)
```

---

## Project Structure

```text
autonomous-perception-dashboard/
├── .github/
│   └── workflows/
│       └── ci.yml             # GitHub Actions CI (compileall + hygiene + pytest)
├── app/
│   ├── assets/                # Verified perception screenshot & demo GIF
│   └── dashboard.py           # Streamlit web application
├── data/                      # Sample data directory (optional runtime demo/ folder)
├── datasets/
│   └── coco128/               # Ultralytics COCO128 sample (GPL-3.0)
├── src/
│   ├── analytics.py           # DataFrame aggregation, density classification & insights
│   ├── config.py              # Paths, thresholds, device & model path defaults
│   ├── download_youtube.py    # yt-dlp helper for YouTube video ingestion
│   ├── tracker.py             # DeepSORT wrapper (CPU/GPU auto-detect) & speed heuristic
│   ├── train_yolo.py          # CLI training script (--data coco8.yaml / bdd100k.yaml)
│   └── yolo_detector.py       # YOLOv8 detector & frame annotation helpers
├── tests/
│   ├── test_analytics.py      # Unit tests for analytics aggregation & density logic
│   └── test_tracker.py        # Unit tests for speed math, CPU/GPU flags & requirements
├── av_starter.yaml            # Sample custom YAML config
├── bdd100k.yaml               # Reference BDD100K dataset YAML config
├── requirements.txt           # Project runtime & testing dependencies
├── LICENSE                    # MIT License
└── README.md                  # Project documentation
```

---

## Installation (Windows)

```powershell
# 1. Clone the repository
git clone https://github.com/Eslammohammedd/autonomous-perception-dashboard.git
cd autonomous-perception-dashboard

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(Optional)* If you have an NVIDIA GPU on Windows, install a CUDA-enabled PyTorch build matching your CUDA driver from [pytorch.org](https://pytorch.org/get-started/locally/). On CPU-only machines, both YOLOv8 and DeepSORT automatically fall back to CPU execution.

---

## Usage

### Launch the Streamlit Dashboard

```powershell
streamlit run app/dashboard.py
```

1. Upload a local video (`.mp4`, `.avi`, `.mov`) or paste a YouTube URL in the **Video Upload** tab.
2. Adjust confidence threshold, inference resolution, tracking stability (`n_init`), privacy blur, or night vision in the sidebar.
3. Click **Run Analysis** to process frames and download the annotated MP4 output.
4. Open the **Analytics Dashboard** tab to explore charts, heatmaps, CSV logs, and JSON insights.

### Run YOLOv8 Training (Optional)

```powershell
# Quick smoke test on Ultralytics coco8.yaml (default)
python src/train_yolo.py

# Fine-tune using an explicit dataset YAML (requires local BDD100K dataset files)
python src/train_yolo.py --data bdd100k.yaml --epochs 50 --batch 16
```

### Run Unit Tests

```powershell
python -m pytest tests -q
```

---

## Environment Variables (Optional Integrations)

The core local YOLOv8 + DeepSORT KITTI pipeline runs without any external API keys. Optional integrations read credentials exclusively from environment variables (see [`.env.example`](.env.example); never commit `.env`):

- `HF_TOKEN` (optional): Read-only Hugging Face token used by `streamlit_app.py` to download private fine-tuned KITTI weights.
- `ROBOFLOW_API_KEY` (optional): Required only when running the standalone `src/multi_perception.py` Roboflow script.

---

## Dataset & Weights

- **Default Runtime Weights:** By default, `src/config.py` checks for a locally trained `best.pt` checkpoint under `runs/detect/AV_Perception/AV_Starter_Model-3/weights/best.pt` and automatically falls back to standard pretrained **`yolov8n.pt`** (downloaded on demand by Ultralytics).
- **Optional Fine-Tuning:** `bdd100k.yaml` and `av_starter.yaml` are reference configurations for custom training via `src/train_yolo.py --data <yaml>`. Full BDD100K datasets and custom weights are not committed to this repository.
- **Bundled Sample Data:** `datasets/coco128/` is the Ultralytics COCO128 sample included for experimentation under GPL-3.0 (see `datasets/coco128/LICENSE`).

---

## Real Performance Benchmark & KITTI Fine-Tuning

> **Portfolio & Case Study:** [Eslam Mohammed Portfolio](https://eslammohammedd.github.io/portfolio/) · [Autonomous Perception Case Study](https://eslammohammedd.github.io/portfolio/projects/autonomous-perception.html)

### 1. Held-Out KITTI 4-Class Detection Results (`952` Test Images, `5,439` Instances)
- **Dataset & License:** KITTI 2D Object Detection (`CC BY-NC-SA 3.0`), `6,354` clean images (`tram`/`misc` excluded) mapped to 4 classes (`car`, `truck`, `pedestrian`, `cyclist`).
- **Scene-Overlap Control:** Visual-embedding connected-component clustering (`cosine sim > 0.985` → `5,524` scene clusters) split stratified `70/15/15` (`4,447` train / `955` val / `952` held-out test).
- **Training Setup:** `yolov8n.pt`, `25` epochs, `batch=32`, `imgsz=640`, `AMP=True`, `NVIDIA L4 GPU (22.5 GB VRAM)`.

| Model (Same `952` Held-Out KITTI Test Images) | Precision | Recall | F1 (Harmonic Mean of Mean P/R) | Macro-F1 (Arithmetic Mean) | mAP50 | mAP50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Pretrained COCO (`yolov8n.pt`)** | `0.3839` | `0.3690` | `0.3763` | `0.3742` | `0.3155` | `0.1633` |
| **Fine-Tuned KITTI 4-Class (`best.pt`)** | **`0.8461`** | **`0.7120`** | **`0.7733`** | **`0.7692`** | **`0.7845` (+148.6%)** | **`0.5213` (+219.3%)** |

- **Per-Class Fine-Tuned `mAP50`:** `car: 0.9348` (baseline `0.7105`), `truck: 0.8549` (baseline `0.2073`), `cyclist: 0.7334` (baseline `0.0216` — note: COCO lacks a combined rider+bicycle `cyclist` class), `pedestrian: 0.6147` (baseline `0.3229`).

### 2. Throughput & Latency Benchmark (`1,000` Video Frames, `768×432`, `NVIDIA L4 GPU`)
Protocol: `20` warm-up frames excluded, `1,000` measured frames on `NVIDIA L4 GPU`.

| Pipeline Mode | Avg Throughput | Median Latency | P95 Latency | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Fine-Tuned KITTI Detection Only (`YOLOv8n`)** | **`102.61 FPS`** | — | — | `104.47 FPS` (`9.43 ms` median) on `952` single-image `640px` KITTI test batch-1 |
| **Fine-Tuned KITTI Detection + DeepSORT Tracking** | **`39.60 FPS`** | **`24.83 ms`** | **`32.54 ms`** | Tracking throughput only (`MOTA`/`IDF1`/`HOTA` not measured; no GT tracking IDs) |
| **CPU Inference (Streamlit Community Cloud Free Tier)** | `~4–6 FPS` | `~150–250 ms` | — | Lightweight CPU demo mode |

> **Historical Pretrained COCO Benchmark (Separate Conditions):** An earlier pretrained COCO `yolov8n.pt` 1,000-frame benchmark measured `106.47 FPS` (model-only) and `72.02 FPS` (full pipeline) under different detection density; those numbers apply only to the legacy pretrained COCO weights and not to the fine-tuned KITTI model above.
>
> **Calibration Disclaimer:** Monocular speed and distance estimates remain approximate heuristics without camera intrinsic calibration and a perspective/homography transform.

---

## Evaluation & Calibration Limitations

- **Uncalibrated Monocular Speed & Distance:** Speed (`estimate_speed()` in `src/tracker.py`) uses 2D pixel displacement between consecutive track centers divided by a fixed placeholder `px_per_meter` constant, and distance (`~m` overlay in `app/dashboard.py`) uses bounding-box pixel width with an assumed focal length and vehicle width.
- **Why Estimates Are Approximate:** Without **camera intrinsic calibration**, **camera height/pitch**, and a **perspective/homography transform** (mapping image pixels to ground-plane meters), objects moving diagonally or farther from the camera suffer perspective foreshortening.
- **Proximity Alerts:** Collision/proximity warnings are simple 2D bounding-box area heuristics (`> 5%` of frame area), not calibrated Time-to-Collision (TTC) or depth sensing.
- **Hardware Dependence:** Hardware throughput (FPS) and object detection performance depend directly on the chosen model weights, input resolution, and GPU/CPU hardware; the benchmark table above reports the specific `NVIDIA L4` 1,000-frame run on `car-detection.mp4` + `person-bicycle-car-detection.mp4` (`768x432`, `20` warm-up frames).

---

## Future Improvements

- Add interactive **homography / perspective calibration** (4-point ground-plane mapping) so speed and distance estimates reflect real-world metric coordinates.
- Support **ByteTrack / BoT-SORT** comparison alongside DeepSORT and evaluate MOTA/IDF1 on labeled traffic sequences.
- Add **lane/ROI crossing counters** (virtual tripwires) for directional vehicle flow analysis.
- Add **Streamlit integration tests** and reproducible offline video regression checks in CI.

---

## License & Author

- **License:** MIT — see [LICENSE](LICENSE). The bundled `datasets/coco128/` sample retains its original GPL-3.0 license.
- **Author:** Eslam Mohammed — [GitHub](https://github.com/Eslammohammedd) | [LinkedIn](https://www.linkedin.com/in/eslammohammedd/) | eng.eslammohammedd@gmail.com
