"""Security and configuration tests for optional Roboflow integration and core modules."""

import re
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src import config
from src.analytics import build_dataframe, compute_insights
from src.multi_perception import MultiPerceptionStack, get_roboflow_api_key


def test_missing_roboflow_api_key_raises_gracefully(monkeypatch):
    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
    with pytest.raises(ValueError) as exc_info:
        get_roboflow_api_key()
    msg = str(exc_info.value)
    assert "ROBOFLOW_API_KEY" in msg
    assert "Local YOLOv8 KITTI inference works without this key" in msg


def test_safe_roboflow_api_key_loading_from_env(monkeypatch):
    dummy_val = "example_placeholder_value_not_real"
    monkeypatch.setenv("ROBOFLOW_API_KEY", dummy_val)
    assert get_roboflow_api_key() == dummy_val


def test_no_secret_leakage_through_exceptions(monkeypatch, capsys):
    dummy_secret = "dummy_secret_sentinel_987654"
    monkeypatch.setenv("ROBOFLOW_API_KEY", dummy_secret)

    class _FailingRoboflow:
        def __init__(self, api_key):
            raise ConnectionError(f"Auth failed for key={api_key}")

    with patch("src.multi_perception.Roboflow", _FailingRoboflow):
        with pytest.raises(RuntimeError) as exc_info:
            MultiPerceptionStack()

    assert dummy_secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)
    captured = capsys.readouterr()
    assert dummy_secret not in captured.out
    assert dummy_secret not in captured.err


def test_no_hardcoded_api_keys_in_source_files():
    assignment_re = re.compile(
        r"""(?i)\b(?:api_key|roboflow_api_key|hf_token|secret_key)\s*=\s*['"]([A-Za-z0-9_\-]{12,})['"]"""
    )
    token_prefix_re = re.compile(r"\b(?:hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{20,})\b")

    violations = []
    for path in list((REPO_ROOT / "src").rglob("*.py")) + [REPO_ROOT / "streamlit_app.py"]:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if assignment_re.search(line) or token_prefix_re.search(line):
                violations.append(f"{path.relative_to(REPO_ROOT)}:{lineno}")

    assert violations == [], f"Potential hardcoded credential(s) found: {violations}"


def test_core_local_pipeline_works_without_roboflow_key(monkeypatch):
    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
    assert config.DATA_DIR.name == "data"
    df = build_dataframe(
        [
            {
                "frame_id": 1,
                "timestamp_s": 0.0,
                "counts": {"car": 2, "person": 1},
                "total_in_frame": 3,
                "fps": 30.0,
                "inference_ms": 20.0,
            }
        ]
    )
    insights = compute_insights(df)
    assert len(df) == 1
    assert df["total"].iloc[0] == 3
    assert insights["total_frames"] == 1
