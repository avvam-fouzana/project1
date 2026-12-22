"""Headless Streamlit AppTest suite verifying all five Phase I pages."""

from __future__ import annotations

from pathlib import Path
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_dashboard_loads_sample_paper_and_navigates_pages():
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception

    # Load sample paper from Overview page
    at.button(key="overview_load_sample_btn").click().run(timeout=15)
    assert not at.exception
    assert at.session_state["active_pdf"] is not None
    assert len(at.metric) >= 4

    # Navigate to PDF Extraction page (Module 1)
    at.switch_page("app_pages/extraction.py").run(timeout=15)
    assert not at.exception
    assert len(at.metric) >= 4

    # Navigate to TextRank Summary page (Module 2A)
    at.switch_page("app_pages/summarization.py").run(timeout=15)
    assert not at.exception
    at.segmented_control(key="summary_length_control").set_value("Short").run(timeout=15)
    assert not at.exception
    assert any("Short extractive summary" in s.value for s in at.subheader)

    # Navigate to Question Search page (Module 2B)
    at.switch_page("app_pages/question_search.py").run(timeout=15)
    assert not at.exception
    at.text_input(key="qa_query_text_input").set_value("What accuracy did Random Forest achieve?")
    at.form_submit_button[0].click().run(timeout=15)
    assert not at.exception
    assert at.session_state["qa_last_result"].found is True

    # Navigate to About Phase I page
    at.switch_page("app_pages/about.py").run(timeout=15)
    assert not at.exception
    assert len(at.table) >= 1
