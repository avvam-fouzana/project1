"""Module 2B: TF-IDF & Cosine Similarity Question-Based Sentence Retrieval."""

from __future__ import annotations

import streamlit as st

from src.config import SUGGESTED_QUESTIONS
from src.pdf_extractor import ExtractedPDF
from src.question_answering import QuestionSearchError
from src.ui_state import render_empty_document_state, run_question_search

st.caption(
    "Module 2 "
)

active: ExtractedPDF | None = st.session_state.active_pdf
if active is None:
    active = render_empty_document_state("question_search")

if active is not None:
    with st.container(border=True):
        st.markdown("**Suggested academic questions**")
        picked_suggestion = st.pills(
            "Suggested questions",
            options=SUGGESTED_QUESTIONS,
            selection_mode="single",
            key="qa_suggested_pills",
            label_visibility="collapsed",
        )

        default_query = picked_suggestion if picked_suggestion else st.session_state.qa_question_input

        with st.form("qa_search_form", border=False):
            q_col, btn_col = st.columns([4, 1], vertical_alignment="bottom")
            with q_col:
                question_text = st.text_input(
                    "Ask a question about the uploaded paper",
                    value=default_query,
                    placeholder="e.g., Which algorithm achieved the highest accuracy?",
                    key="qa_query_text_input",
                )
            with btn_col:
                submitted = st.form_submit_button(
                    "Search paper",
                    type="primary",
                    icon=":material/search:",
                    width="stretch",
                )

            opt_c1, opt_c2, opt_c3 = st.columns([1.2, 1.2, 1.3], vertical_alignment="center")
            with opt_c1:
                top_k = st.slider("Max matching sentences", min_value=1, max_value=6, value=3, key="qa_top_k")
            with opt_c2:
                min_sim = st.slider(
                    "Minimum cosine similarity",
                    min_value=0.03,
                    max_value=0.30,
                    value=0.08,
                    step=0.01,
                    key="qa_min_sim",
                )
            with opt_c3:
                exclude_noise = st.checkbox(
                    "Exclude references & appendix",
                    value=True,
                    key="qa_exclude_noise",
                )

    should_run = submitted or (
        picked_suggestion is not None and picked_suggestion != st.session_state.get("qa_last_pill")
    )
    if picked_suggestion is not None:
        st.session_state.qa_last_pill = picked_suggestion

    if should_run:
        active_query = picked_suggestion if (picked_suggestion and not submitted) else question_text
        st.session_state.qa_question_input = active_query
        try:
            result = run_question_search(
                extracted=active,
                question=active_query,
                top_k=top_k,
                min_similarity=min_sim,
                exclude_noise_sections=exclude_noise,
            )
            st.session_state.qa_last_result = result
        except QuestionSearchError as exc:
            st.session_state.qa_last_result = None
            st.warning(str(exc), icon=":material/warning:", title="Search query needed")

    result = st.session_state.qa_last_result
    if result is not None:
        if result.query_keywords:
            st.markdown(
                "**Query keywords:** "
                + " ".join(f":gray-badge[{kw}]" for kw in result.query_keywords)
            )

        if not result.found:
            st.warning(
                result.message,
                icon=":material/search_off:",
                title="No relevant match found",
            )
            st.caption(
                "Tip: Try broader domain terms from the paper or lower the minimum cosine similarity threshold."
            )
        else:
            st.success(result.message, icon=":material/check_circle:")
            for rank, match in enumerate(result.matches, start=1):
                score_color = "green" if match.relevance_percent >= 25 else "blue"
                with st.container(border=True):
                    st.markdown(
                        f"**Match #{rank}** "
                        f":{score_color}-badge[{match.relevance_percent:.1f}% relevance (cos {match.relevance_score:.3f})] "
                        f":gray-badge[Page {match.page_number} · {match.section_heading} · Sentence #{match.sentence_index}]"
                    )
                    st.markdown(match.highlighted_markdown)
                    st.caption(f"Matched terms: {', '.join(match.matched_terms)}")
