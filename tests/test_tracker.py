from collections import deque
from pathlib import Path
import re
from types import SimpleNamespace

import src.tracker as tracker_mod
from src.tracker import VehicleTracker, _resolve_use_gpu, estimate_speed


def test_estimate_speed_uses_last_two_points():
    trails = {1: deque([(0, 0), (10, 0)], maxlen=10)}
    speeds = estimate_speed(trails, fps=30, px_per_meter=10)
    assert speeds[1] == 108.0


def test_estimate_speed_short_trail_is_zero():
    trails = {1: deque([(5, 5)], maxlen=10)}
    assert estimate_speed(trails, fps=30)[1] == 0.0


def test_estimate_speed_multiple_tracks():
    trails = {
        1: deque([(0, 0), (0, 10)], maxlen=10),
        2: deque([(3, 4)], maxlen=10),
    }
    speeds = estimate_speed(trails, fps=10, px_per_meter=5)
    assert speeds[1] == 72.0
    assert speeds[2] == 0.0


def test_resolve_use_gpu_when_torch_missing(monkeypatch):
    monkeypatch.setattr(tracker_mod, "TORCH_OK", False)
    monkeypatch.setattr(tracker_mod, "torch", None)
    assert _resolve_use_gpu() is False


def test_resolve_use_gpu_cpu_and_cuda(monkeypatch):
    monkeypatch.setattr(tracker_mod, "TORCH_OK", True)

    fake_cpu_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setattr(tracker_mod, "torch", fake_cpu_torch)
    assert _resolve_use_gpu() is False

    fake_gpu_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    monkeypatch.setattr(tracker_mod, "torch", fake_gpu_torch)
    assert _resolve_use_gpu() is True


def test_vehicle_tracker_cpu_fallback_flags(monkeypatch):
    captured = []

    class FakeDeepSort:
        def __init__(self, **kwargs):
            captured.append(kwargs)

    monkeypatch.setattr(tracker_mod, "DEEPSORT_OK", True)
    monkeypatch.setattr(tracker_mod, "TORCH_OK", False)
    monkeypatch.setattr(tracker_mod, "torch", None)
    monkeypatch.setattr(tracker_mod, "DeepSort", FakeDeepSort, raising=False)

    tracker = VehicleTracker()
    tracker.reset()

    assert len(captured) == 2
    for kwargs in captured:
        assert kwargs["embedder_gpu"] is False
        assert kwargs["half"] is False


def test_vehicle_tracker_cuda_flags(monkeypatch):
    captured = []

    class FakeDeepSort:
        def __init__(self, **kwargs):
            captured.append(kwargs)

    fake_gpu_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    monkeypatch.setattr(tracker_mod, "DEEPSORT_OK", True)
    monkeypatch.setattr(tracker_mod, "TORCH_OK", True)
    monkeypatch.setattr(tracker_mod, "torch", fake_gpu_torch)
    monkeypatch.setattr(tracker_mod, "DeepSort", FakeDeepSort, raising=False)

    tracker = VehicleTracker()
    tracker.reset()

    assert len(captured) == 2
    for kwargs in captured:
        assert kwargs["embedder_gpu"] is True
        assert kwargs["half"] is True


def test_requirements_lists_core_runtime_packages():
    req_path = Path(__file__).resolve().parent.parent / "requirements.txt"
    lines = req_path.read_text(encoding="utf-8").splitlines()
    packages = set()
    for raw in lines:
        cleaned = raw.split("#", 1)[0].strip()
        if not cleaned:
            continue
        pkg = re.split(r"[><=!~;\[]", cleaned, maxsplit=1)[0].strip().lower()
        if pkg:
            packages.add(pkg)

    expected = {
        "numpy",
        "pandas",
        "torch",
        "torchvision",
        "ultralytics",
        "deep-sort-realtime",
        "streamlit",
        "plotly",
        "yt-dlp",
        "scipy",
        "scikit-learn",
        "matplotlib",
        "pyyaml",
        "pytest",
    }
    assert expected.issubset(packages)
    assert "opencv-python" in packages or "opencv-python-headless" in packages
