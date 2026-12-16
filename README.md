<div align="center">
  <img src="https://img.icons8.com/fluency/96/artificial-intelligence.png" alt="AI Icon" width="80"/>
  <h1>🚗 Autonomous Vehicle Perception Module</h1>
  <p><strong>Traffic Intelligence & Object Tracking Prototype</strong></p>

  <p>
    <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10+-blue.svg" alt="Python Version"/></a>
    <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-PyTorch-EE4C2C.svg" alt="PyTorch"/></a>
    <a href="https://github.com/ultralytics/ultralytics"><img src="https://img.shields.io/badge/YOLO-v8-blueviolet.svg" alt="YOLOv8"/></a>
    <a href="https://streamlit.io/"><img src="https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg" alt="Streamlit"/></a>
    <a href="https://github.com/Eslammohammedd/autonomous-perception-dashboard/actions/workflows/ci.yml"><img src="https://github.com/Eslammohammedd/autonomous-perception-dashboard/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  </p>
</div>

> **Note to Recruiters & Reviewers:** This **Computer Vision Prototype / Demo** explores object detection, multi-object tracking, and traffic analytics using **YOLOv8**, **DeepSORT**, **OpenCV**, and a **Streamlit** dashboard.

---

## 🌟 Overview
The **Autonomous Vehicle Perception Module** is a **Computer Vision Prototype / Demo** for traffic video analysis. Powered by **YOLOv8**, **DeepSORT**, and **OpenCV** inside a **Streamlit** dashboard, it processes dashcam or traffic footage to visualize object detection, multi-object tracking, and basic traffic analytics.

---

## 🔥 Key Technical Features

- **🎯 Multi-Object Tracking:** Detects and tracks cars, trucks, buses, pedestrians, and road objects using YOLOv8 and `deep-sort-realtime` (DeepSORT).
- **📏 Monocular Distance Approximation:** Geometrically approximates relative distance from bounding-box proportions using a single camera view (rough uncalibrated estimate; not a replacement for LiDAR).
- **🚨 Proximity Alerts:** Computes bounding-box screen area to trigger UI/video warnings when a vehicle exceeds configurable size thresholds (down to 5% screen area).
- **🕵️ Privacy Blur Mode (Demo):** Applies OpenCV Gaussian blurring to detected bounding boxes (vehicles and pedestrians) as a visual anonymization demonstration.
- **🌙 Night Vision Enhancement:** Uses dynamic Gamma Correction algorithms via OpenCV to brighten dark or low-visibility footage.
- **🔗 Direct YouTube Integration:** Uses `yt-dlp` so users can paste a YouTube link into the UI for download and analysis.
- **🤖 Automated Traffic Summary:** Generates a textual summary analyzing traffic counts, peak congestion periods, and metrics from Pandas DataFrames.
- **📥 Processed Video Export:** Downloads the rendered, annotated video (with bounding boxes, trails, and speed/distance overlays) directly from the browser.

---

## 🛠️ Technology Stack

| Domain | Technology |
| :--- | :--- |
| **Object Detection** | Ultralytics YOLOv8 (Pre-trained weights; optional custom weights) |
| **Object Tracking** | DeepSORT (`deep-sort-realtime`) |
| **Computer Vision** | OpenCV (cv2) |
| **Data & Analytics** | Pandas, Plotly Express |
| **Frontend UI** | Streamlit (Custom CSS) |
| **Video Ingestion** | `yt-dlp` |

---

## 📂 Project Structure

```text
Autonomous Vehicle Perception Module/
├── app/
│   └── dashboard.py           # Streamlit Web Application & UI
├── data/
│   └── demo/                  # Auto-downloaded YouTube footage
├── src/
│   ├── analytics.py           # Pandas dataframe building and summary text generation
│   ├── config.py              # Centralized hyperparameters & thresholds
│   ├── download_youtube.py    # yt-dlp integration script
│   ├── tracker.py             # DeepSORT class and Speed/Distance Logic
│   └── yolo_detector.py       # YOLOv8 Inference engine
└── README.md                  # Project documentation
```

---

## 🧠 Model Training & Datasets

The perception pipeline uses **Ultralytics YOLOv8** pre-trained weights by default, while training configuration baselines (`bdd100k.yaml`, `av_starter.yaml`) and training scripts (`src/train_yolo.py`) are included for experimentation:
- **BDD100K / Custom Training Configs:** Reference YAML configurations are provided for fine-tuning workflows.
- **COCO128 Sample:** A small sample dataset is included under `datasets/coco128/` for testing and experimentation.

*(Note: Full BDD100K datasets and custom-trained `best.pt` weights are not bundled in this repository. Standard pre-trained YOLOv8 weights are downloaded automatically by Ultralytics if not present locally).*

---

## 🚀 Quick Start Guide

### 1. Clone & Environment Setup
Ensure you have a Python environment (with optional CUDA support for faster inference).

```bash
# Clone the repository
git clone https://github.com/Eslammohammedd/autonomous-perception-dashboard.git
cd autonomous-perception-dashboard

# Install dependencies
pip install -r requirements.txt
```

### 2. Launch the Dashboard
Start the Streamlit application:
```bash
streamlit run app/dashboard.py
```

### 3. Usage Instructions
1. **Upload or Paste:** Drag and drop an `.mp4` file OR paste a YouTube URL into the provided text box.
2. **Configure (Sidebar):** Adjust `Inference Size`, turn on `Privacy Mode`, or enable `Estimate Distance`.
3. **Analyze:** Click **🚀 Run Analysis** to view live tracking, proximity alerts, and speed/distance approximations.
4. **Export & Reports:** Head over to the **📊 Analytics Dashboard** tab to read the summary, view the Density Heatmap, and download the annotated video.

---

## 🧪 Testing

```bash
python -m pytest tests -q
```

The suite covers analytics aggregation and speed-estimation geometry. CI runs it on every push and pull request.

## 📚 Dataset Notes

- `datasets/coco128/` is the Ultralytics COCO128 sample provided under GPL-3.0; see `datasets/coco128/LICENSE`.
- BDD100K and other full datasets are referenced for provenance only and are not committed.
- Speed and distance estimates are rough approximations without camera calibration.

## 📄 License

MIT — see [LICENSE](LICENSE). The COCO128 sample retains its original GPL-3.0 license.

---

## 👨‍💻 Author & Contact

**Eslam Mohammed**
AI & Computer Vision Engineer
- 💼 LinkedIn: [Eslam Mohammed](https://www.linkedin.com/in/eslammohammedd/)
- 🐙 GitHub: [Eslammohammedd](https://github.com/Eslammohammedd)
- 📧 Email: [eng.eslammohammedd@gmail.com](mailto:eng.eslammohammedd@gmail.com)

*Feel free to reach out for collaborations, discussions on Autonomous Systems, or Computer Vision opportunities!*
