"""About Phase I: Synopsis metadata, architecture diagram, and Phase I vs. Phase II scope."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import (
    OUT_OF_SCOPE_NOTES,
    PHASE_1_MODULES,
    PHASE_2_OUTLOOK,
    STUDENT_DETAILS,
    SYNOPSIS_TITLE,
)

st.caption(f"Academic Work Proposal Prototype — {SYNOPSIS_TITLE}")

col_meta, col_scope = st.columns([1.1, 1], gap="medium")

with col_meta.container(border=True, height="stretch"):
    st.subheader("Candidate & project metadata", icon=":material/badge:")
    meta_rows = [{"Field": k, "Value": v} for k, v in STUDENT_DETAILS.items()]
    st.table(
        pd.DataFrame(meta_rows),
        border="horizontal",
        hide_index=True,
        hide_header=True,
        alt="Candidate, supervisor, and institution metadata for the Phase I project",
    )

with col_scope.container(border=True, height="stretch"):
    st.subheader("Phase I boundaries & offline guarantees", icon=":material/verified_user:")
    for note in OUT_OF_SCOPE_NOTES:
        st.markdown(f":material/check_small: {note}")
    st.space("small")
    st.info(
        "This repository implements strictly Semester 3 (Phase I): Modules 1 and 2. "
        "Document similarity comparison (Module 3) and PDF analysis report generation "
        "(Module 4) belong to Semester 4 (Phase II).",
        icon=":material/info:",
        title="Phase I scope notice",
    )

st.subheader("Phase I processing architecture", icon=":material/account_tree:")
with st.container(border=True):
    st.mermaid_chart(
        """
        flowchart LR
            A["Academic PDF Upload"] --> B["PyMuPDF Validation & Layout Extraction"]
            B --> C["Regex Cleaning & Section Parsing"]
            C --> D["Academic Sentence Tokenization"]
            D --> E["TextRank + MMR Summarizer (Short / Medium / Long)"]
            D --> F["TF-IDF + Cosine Question Search"]
            B --> G["Page Preview & TXT Export"]
        """,
        alt="Phase I architecture flowchart from PDF upload and PyMuPDF extraction to TextRank summarization and TF-IDF question search",
        width="stretch",
    )

st.subheader("Semester-wise module roadmap", icon=":material/timeline:")
roadmap_rows = [
    {
        "Module": m["module"],
        "Name": m["title"],
        "Phase": "Semester 3 (Phase I)",
        "Status": m["status"],
    }
    for m in PHASE_1_MODULES
] + [
    {
        "Module": m["module"],
        "Name": m["title"],
        "Phase": "Semester 4 (Phase II)",
        "Status": m["status"],
    }
    for m in PHASE_2_OUTLOOK
]
st.dataframe(
    pd.DataFrame(roadmap_rows),
    hide_index=True,
    width="stretch",
    alt="Semester-wise module implementation roadmap distinguishing Phase I and Phase II",
)
