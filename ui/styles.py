"""Scoped dark CV workspace styling for Autonomous Perception Dashboard."""
from __future__ import annotations

ADAS_CSS = """
<style>
  .adas-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    background: #0F172A;
    color: #F8FAFC;
    border: 1px solid #1E293B;
    border-left: 4px solid #06B6D4;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 12px;
  }
  .adas-header h2 { margin: 0; font-size: 1.25rem; color: #F8FAFC; }
  .adas-header p { margin: 2px 0 0 0; font-size: 0.86rem; color: #CBD5E1; }
  .adas-pill {
    display: inline-block;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
  }
  .adas-pill-ok { background: #0E7490; color: #ECFEFF; }
  .adas-pill-off { background: #991B1B; color: #FEF2F2; }
  div[data-testid="stMetric"] {
    border: 1px solid rgba(148, 163, 184, 0.3);
    border-top: 3px solid #06B6D4;
    border-radius: 8px;
    padding: 10px 12px;
  }
</style>
"""
