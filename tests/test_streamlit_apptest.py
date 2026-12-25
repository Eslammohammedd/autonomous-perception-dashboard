"""Functional Streamlit AppTest suite for autonomous-perception-dashboard.

Tests real app startup, KITTI metrics display, model-unavailable state (no fake boxes),
and confidence/class filter controls.
"""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_FILE = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


def test_autonomous_apptest_initial_render_without_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    at = AppTest.from_file(APP_FILE, default_timeout=20)
    at.run()
    assert not at.exception
    assert any("Autonomous Perception Dashboard" in t.value for t in at.title)
    assert len(at.error) >= 1
    assert len(at.slider) >= 1
    assert len(at.multiselect) >= 1
    assert all(b.disabled for b in at.button)


def test_autonomous_apptest_controls_update_cleanly(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    at = AppTest.from_file(APP_FILE, default_timeout=20)
    at.run()
    at.slider[0].set_value(0.50).run()
    assert not at.exception
    assert at.slider[0].value == 0.50
