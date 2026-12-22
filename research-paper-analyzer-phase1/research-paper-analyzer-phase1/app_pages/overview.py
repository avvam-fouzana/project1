"""Phase I Dashboard: PDF intake, sample loader, document KPIs, and keyword overview."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import APP_SUBTITLE, PHASE_1_MODULES
from src.pdf_extractor import ExtractedPDF, PDFExtractionError
from src.ui_state import (
    cached_summarize,
    cached_top_keywords,
    list_sample_papers,
    load_pdf_into_state,
    load_sample_paper,
)

st.caption(APP_SUBTITLE)

upload_col, sample_col = st.columns(2, gap="medium")

with upload_col.container(border=True, height="stretch"):
    st.subheader("Upload research paper", icon=":material/upload_file:")
    st.caption(
        "Upload a text-based academic PDF. All extraction, preprocessing, "
        "TextRank summarization, and TF-IDF search execute locally offline."
    )
    uploaded_file = st.file_uploader(
        "Upload PDF document",
        type=["pdf"],
        key="overview_pdf_uploader",
        label_visibility="collapsed",
    )
    if uploaded_file is not None:
        try:
            loaded = load_pdf_into_state(
                uploaded_file.getvalue(),
                uploaded_file.name,
                "Uploaded PDF",
            )
            st.success(
                f"Ready: **{loaded.detected_title}** ({loaded.page_count} pages, {loaded.word_count:,} words)",
                icon=":material/check_circle:",
            )
        except PDFExtractionError as exc:
            st.error(str(exc), icon=":material/error:", title="Invalid PDF document")

with sample_col.container(border=True, height="stretch"):
    st.subheader("Quick-load sample paper", icon=":material/library_books:")
    st.caption(
        "Use one of the bundled verification papers from sample_papers/ to "
        "demonstrate Module 1 and Module 2 immediately."
    )
    samples = list_sample_papers()
    if samples:
        chosen_sample = st.selectbox(
            "Choose a bundled sample paper",
            options=[p.name for p in samples],
            key="overview_sample_select",
        )
        st.space("stretch")
        if st.button(
            "Analyze selected sample",
            key="overview_load_sample_btn",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
        ):
            target = next(p for p in samples if p.name == chosen_sample)
            try:
                loaded = load_sample_paper(target)
                st.toast(f"Loaded '{loaded.filename}'", icon=":material/check_circle:")
                st.rerun()
            except PDFExtractionError as exc:
                st.error(str(exc), icon=":material/error:")
    else:
        st.info("Place sample PDF files inside sample_papers/ to enable quick loading.")

active: ExtractedPDF | None = st.session_state.active_pdf

if active is not None:
    st.subheader("Active document overview", icon=":material/article:")
    with st.container(border=True):
        title_col, action_col = st.columns([3, 1], vertical_alignment="center")
        with title_col:
            st.markdown(f"**{active.detected_title}**")
            author_note = f" · Author: {active.metadata['author']}" if active.metadata.get("author") else ""
            st.caption(f"File: `{active.filename}` · Source: {st.session_state.active_source_label}{author_note}")
        with action_col:
            if st.button(
                "Open summary",
                key="overview_goto_summary",
                type="primary",
                icon=":material/summarize:",
                width="stretch",
            ):
                st.switch_page("app_pages/summarization.py")

    with st.grid(4):
        st.metric(
            "Pages",
            f"{active.page_count}",
            icon=":material/auto_stories:",
            border=True,
            height="stretch",
        )
        st.metric(
            "Word count",
            f"{active.word_count:,}",
            icon=":material/text_fields:",
            border=True,
            height="stretch",
        )
        st.metric(
            "Detected sections",
            f"{len(active.sections)}",
            icon=":material/view_list:",
            border=True,
            height="stretch",
        )
        st.metric(
            "Estimated read time",
            f"{active.reading_time_minutes} min",
            icon=":material/schedule:",
            border=True,
            height="stretch",
        )

    summary_preview = cached_summarize(
        st.session_state.active_pdf_hash,
        "Short",
        True,
        active,
    )
    keywords = cached_top_keywords(
        st.session_state.active_pdf_hash,
        10,
        active.analysis_text,
    )

    left_panel, right_panel = st.columns([1.15, 1], gap="medium")
    with left_panel.container(border=True, height="stretch"):
        st.subheader("Executive TextRank preview", icon=":material/auto_awesome:")
        st.caption(
            f"Short extractive digest ({summary_preview.selected_count} of "
            f"{summary_preview.total_sentences} sentences · {summary_preview.reduction_percent}% reduction)"
        )
        st.markdown(summary_preview.summary_text)
        if summary_preview.key_topics:
            topic_badges = " ".join(f":blue-badge[{topic}]" for topic in summary_preview.key_topics[:6])
            st.markdown(topic_badges)

    with right_panel.container(border=True, height="stretch"):
        st.subheader("Top extracted terms", icon=":material/bar_chart:")
        st.caption("Most frequent non-stopword terms after regex normalization.")
        if keywords:
            kw_df = pd.DataFrame(
                [{"Term": term, "Count": count} for term, count in reversed(keywords)]
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": kw_df},
                    "grid": {"left": 95, "right": 20, "top": 12, "bottom": 28},
                    "xAxis": {"type": "value"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "encode": {"x": "Count", "y": "Term"},
                            "barMaxWidth": 20,
                        }
                    ],
                },
                height=260,
                key="overview_keywords_chart",
                alt="Horizontal bar chart of top extracted non-stopword terms in the active paper",
            )
        else:
            st.caption("No frequent non-stopword terms extracted.")

st.subheader("Phase I implemented modules", icon=":material/deployed_code:")
mod_cols = st.columns(2, gap="medium")
for col, mod in zip(mod_cols, PHASE_1_MODULES):
    with col.container(border=True, height="stretch"):
        st.markdown(f"**{mod['module']}: {mod['title']}** :green-badge[{mod['status']}]")
        st.write(mod["summary"])
        st.space("stretch")
        if mod["module"] == "Module 1":
            if st.button("Open PDF extraction", key="overview_nav_m1", icon=":material/upload_file:", width="stretch"):
                st.switch_page("app_pages/extraction.py")
        else:
            btn_a, btn_b = st.columns(2)
            with btn_a:
                if st.button("Summarizer", key="overview_nav_m2a", icon=":material/summarize:", width="stretch"):
                    st.switch_page("app_pages/summarization.py")
            with btn_b:
                if st.button("Question search", key="overview_nav_m2b", icon=":material/manage_search:", width="stretch"):
                    st.switch_page("app_pages/question_search.py")
