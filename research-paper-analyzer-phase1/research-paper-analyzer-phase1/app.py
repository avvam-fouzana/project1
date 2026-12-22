"""Streamlit entrypoint for Research Paper Analyzer (Semester 3 · Phase I)."""

from __future__ import annotations

import streamlit as st

from src.config import APP_TITLE, PHASE_LABEL
from src.pdf_extractor import ExtractedPDF, PDFExtractionError
from src.ui_state import (
    clear_active_pdf,
    init_session_state,
    list_sample_papers,
    load_sample_paper,
)

st.set_page_config(
    page_title=f"{APP_TITLE} · Phase I",
    page_icon=":material/description:",
    layout="wide",
)

init_session_state()

pages = [
    st.Page(
        "app_pages/overview.py",
        title="Dashboard",
        icon=":material/dashboard:",
        help=(
            "Phase I workspace overview: upload an academic PDF or load a sample "
            "paper, inspect document KPIs, and launch extraction or analysis."
        ),
    ),
    st.Page(
        "app_pages/extraction.py",
        title="PDF extraction",
        icon=":material/upload_file:",
        help=(
            "Module 1: validate PDF files, inspect page-by-page extracted text "
            "and detected sections, preview regex preprocessing, and export TXT."
        ),
    ),
    st.Page(
        "app_pages/summarization.py",
        title="TextRank summary",
        icon=":material/summarize:",
        help=(
            "Module 2A: generate Short, Medium, and Long extractive summaries "
            "using TF-IDF, TextRank, and MMR diversification."
        ),
    ),
    st.Page(
        "app_pages/question_search.py",
        title="Question search",
        icon=":material/manage_search:",
        help=(
            "Module 2B: ask questions about the active paper and retrieve ranked "
            "sentences with TF-IDF cosine similarity and keyword highlights."
        ),
    ),
    
]

page = st.navigation(pages, position="sidebar")

with st.sidebar:
    
    active: ExtractedPDF | None = st.session_state.active_pdf
    with st.container(border=True):
        if active is not None:
            st.markdown("**Active document**")
            st.caption(active.detected_title)
            st.markdown(
                f":green-badge[{active.page_count} pages] "
                f":gray-badge[{active.word_count:,} words]"
            )
            if st.button(
                "Clear document",
                key="sidebar_clear_doc",
                icon=":material/close:",
                width="stretch",
            ):
                clear_active_pdf()
                st.rerun()
        else:
            st.markdown("**No active document**")
            st.caption("Upload a PDF on Dashboard or quick-load a sample below.")
            samples = list_sample_papers()
            if samples:
                sample_choice = st.selectbox(
                    "Quick sample",
                    options=[p.name for p in samples],
                    key="sidebar_sample_select",
                    label_visibility="collapsed",
                )
                if st.button(
                    "Load sample",
                    key="sidebar_load_sample_btn",
                    type="primary",
                    icon=":material/play_arrow:",
                    width="stretch",
                ):
                    target = next(p for p in samples if p.name == sample_choice)
                    try:
                        load_sample_paper(target)
                        st.toast(f"Loaded '{target.name}'", icon=":material/check_circle:")
                        st.rerun()
                    except PDFExtractionError as exc:
                        st.error(str(exc), icon=":material/error:")

st.title(page.title, icon=page.icon)
page.run()
