"""Smoke test: every dashboard page renders without exceptions (demo mode)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PAGES = ["Overview", "Trend Analysis", "Customer Insights", "Fashion Report Intelligence",
         "AI Fashion Analyst", "Prompt Engineering Lab", "About & Methodology"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "")
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception
