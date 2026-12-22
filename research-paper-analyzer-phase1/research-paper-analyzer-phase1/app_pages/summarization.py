"""Module 2A: Extractive Summarization with TextRank, Section Salience, and MMR Diversification."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.pdf_extractor import ExtractedPDF
from src.text_summarizer import SummarizationError
from src.ui_state import (
    build_summary_txt,
    cached_summarize,
    render_empty_document_state,
)

st.caption(
    "Module 2 "
)
active: ExtractedPDF | None = st.session_state.active_pdf
if active is None:
    active = render_empty_document_state("summarization")

if active is not None:
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.2, 1.3, 1.2], vertical_alignment="bottom")
        with c1:
            length_option = st.segmented_control(
                "Summary length",
                options=["Short", "Medium", "Long"],
                default="Medium",
                required=True,
                key="summary_length_control",
            )
        with c2:
            view_mode = st.segmented_control(
                "Presentation mode",
                options=["Cohesive narrative", "Section breakdown"],
                default="Cohesive narrative",
                required=True,
                key="summary_view_mode",
            )
        with c3:
            exclude_noise = st.toggle(
                "Exclude references & appendix",
                value=True,
                key="summary_exclude_noise",
                help="Skip References, Bibliography, Acknowledgments, and Appendix sections when ranking sentences.",
            )

    try:
        summary = cached_summarize(
            st.session_state.active_pdf_hash,
            str(length_option),
            bool(exclude_noise),
            active,
        )
    except SummarizationError as exc:
        st.error(str(exc), icon=":material/error:", title="Summarization error")
    else:
        with st.grid(4):
            st.metric(
                "Original words",
                f"{summary.original_word_count:,}",
                icon=":material/description:",
                border=True,
                height="stretch",
            )
            st.metric(
                "Summary words",
                f"{summary.summary_word_count:,}",
                icon=":material/short_text:",
                border=True,
                height="stretch",
            )
            st.metric(
                "Compression",
                f"{summary.reduction_percent:.1f}%",
                delta=f"-{summary.original_word_count - summary.summary_word_count:,} words",
                delta_color="normal",
                icon=":material/compress:",
                border=True,
                height="stretch",
            )
            st.metric(
                "Sentences selected",
                f"{summary.selected_count} / {summary.total_sentences}",
                icon=":material/format_list_numbered:",
                border=True,
                height="stretch",
            )

        if summary.key_topics:
            st.markdown(
                "**Key extracted topics:** "
                + " ".join(f":blue-badge[{topic}]" for topic in summary.key_topics)
            )

        with st.container(border=True):
            head_left, head_right = st.columns([3, 1], vertical_alignment="center")
            with head_left:
                st.subheader(
                    f"{summary.length_option} extractive summary",
                    icon=":material/auto_awesome:",
                )
                st.caption(f"Document: {active.detected_title}")
            with head_right:
                base_stem = active.filename.rsplit(".", 1)[0]
                st.download_button(
                    "Export summary (.txt)",
                    data=build_summary_txt(active, summary),
                    file_name=f"{base_stem}_{summary.length_option.lower()}_summary.txt",
                    mime="text/plain",
                    icon=":material/download:",
                    key="summary_download_txt",
                    width="stretch",
                )

            if view_mode == "Cohesive narrative":
                for paragraph in summary.summary_text.split("\n\n"):
                    st.write(paragraph)
            else:
                for sec_name, items in summary.section_summaries.items():
                    pages = sorted({item.page_number for item in items})
                    page_label = (
                        f"Page {pages[0]}" if len(pages) == 1 else f"Pages {pages[0]}–{pages[-1]}"
                    )
                    st.markdown(f"**{sec_name}** :gray-badge[{page_label}]")
                    for item in items:
                        st.markdown(f"- {item.text}")

        tab_chart, tab_table = st.tabs(
            [
                ":material/bar_chart: Sentence rank chart",
                ":material/table_chart: Ranked sentences breakdown",
            ],
            on_change="rerun",
        )

        if tab_chart.open:
            with tab_chart:
                chart_df = pd.DataFrame(
                    [
                        {
                            "Sentence": f"S{item.index} (p.{item.page_number})",
                            "TextRank": round(item.textrank_score, 4),
                            "Salience": round(item.score, 4),
                        }
                        for item in summary.ranked_sentences
                    ]
                )
                st.echarts_chart(
                    {
                        "legend": {},
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": chart_df},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value"},
                        "series": [
                            {"type": "bar", "name": "TextRank", "encode": {"x": "Sentence", "y": "TextRank"}},
                            {"type": "bar", "name": "Salience", "encode": {"x": "Sentence", "y": "Salience"}},
                        ],
                    },
                    height=300,
                    key="summary_scores_chart",
                    alt="Grouped bar chart comparing TextRank and section-adjusted salience scores for selected summary sentences",
                )

        if tab_table.open:
            with tab_table:
                ranked_df = pd.DataFrame(
                    [
                        {
                            "Order": idx + 1,
                            "Orig #": item.index,
                            "Page": item.page_number,
                            "Section": item.section_heading,
                            "TextRank": item.textrank_score,
                            "Salience": item.score,
                            "Extracted sentence": item.text,
                        }
                        for idx, item in enumerate(summary.ranked_sentences)
                    ]
                )
                st.dataframe(
                    ranked_df,
                    hide_index=True,
                    width="stretch",
                    alt="Table of selected summary sentences with page, section, and TextRank scores",
                )
