"""Module 1: PDF Upload, Validation, Layout-Aware Extraction, Preprocessing Inspector, and TXT Export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.pdf_extractor import ExtractedPDF, PDFExtractionError
from src.text_preprocessor import clean_text, extract_keywords
from src.ui_state import (
    build_extracted_txt,
    cached_sentence_records,
    load_pdf_into_state,
    render_empty_document_state,
)

st.caption(
    "Module 1 "
)

with st.expander("Upload or replace active PDF", icon=":material/upload_file:"):
    replacement = st.file_uploader(
        "Upload a text-based PDF document",
        type=["pdf"],
        key="extraction_pdf_uploader",
        label_visibility="collapsed",
    )
    if replacement is not None:
        try:
            loaded = load_pdf_into_state(
                replacement.getvalue(),
                replacement.name,
                "Uploaded PDF",
            )
            st.success(
                f"Loaded **{loaded.filename}** ({loaded.page_count} pages, {loaded.word_count:,} words).",
                icon=":material/check_circle:",
            )
        except PDFExtractionError as exc:
            st.error(str(exc), icon=":material/error:", title="PDF validation failed")

active: ExtractedPDF | None = st.session_state.active_pdf
if active is None:
    active = render_empty_document_state("extraction")

if active is not None:
    with st.container(border=True):
        st.markdown(f"### {active.detected_title}")
        meta_parts = [f"File: `{active.filename}`"]
        if active.metadata.get("author"):
            meta_parts.append(f"Author: {active.metadata['author']}")
        if active.excluded_noise_sections:
            meta_parts.append(
                f"Excluded from NLP summary/search by default: {', '.join(active.excluded_noise_sections)}"
            )
        st.caption(" · ".join(meta_parts))

    with st.grid(4):
        st.metric("Pages", f"{active.page_count}", icon=":material/auto_stories:", border=True, height="stretch")
        st.metric("Total words", f"{active.word_count:,}", icon=":material/text_fields:", border=True, height="stretch")
        st.metric("Characters", f"{active.char_count:,}", icon=":material/pin:", border=True, height="stretch")
        st.metric(
            "Detected sections",
            f"{len(active.sections)}",
            icon=":material/view_list:",
            border=True,
            height="stretch",
        )

    tab_sections, tab_pages, tab_preprocess, tab_export = st.tabs(
        [
            ":material/view_list: Detected sections",
            ":material/find_in_page: Page-by-page preview",
            ":material/cleaning_services: Preprocessing pipeline",
            ":material/download: Full text & TXT export",
        ],
        on_change="rerun",
    )

    if tab_sections.open:
        with tab_sections:
            if active.sections:
                sec_df = pd.DataFrame(
                    [
                        {
                            "Section heading": sec.heading,
                            "Role": sec.canonical_type,
                            "Start page": sec.page_start,
                            "Words": sec.word_count,
                            "NLP scope": "Excluded (noise)" if sec.is_reference_or_noise else "Included",
                        }
                        for sec in active.sections
                    ]
                )
                st.dataframe(
                    sec_df,
                    hide_index=True,
                    width="stretch",
                    alt="Table of detected academic sections, page numbers, word counts, and NLP scope",
                )
                chosen_heading = st.selectbox(
                    "Inspect section content",
                    options=[f"{i + 1}. {sec.heading} (p. {sec.page_start})" for i, sec in enumerate(active.sections)],
                    key="extraction_section_select",
                )
                sec_idx = int(chosen_heading.split(".", 1)[0]) - 1
                selected_sec = active.sections[sec_idx]
                with st.container(border=True, height=280):
                    st.caption(f"Role: {selected_sec.canonical_type} · Start page: {selected_sec.page_start} · {selected_sec.word_count} words")
                    st.write(selected_sec.text)
            else:
                st.info("No distinct headings were detected; the document is treated as continuous body prose.")

    if tab_pages.open:
        with tab_pages:
            ctrl_col1, ctrl_col2 = st.columns([1, 1], vertical_alignment="bottom")
            with ctrl_col1:
                page_num = st.selectbox(
                    "Select page",
                    options=[p.page_number for p in active.pages],
                    format_func=lambda n: f"Page {n} of {active.page_count}",
                    key="extraction_page_select",
                )
            with ctrl_col2:
                text_mode = st.segmented_control(
                    "Extraction view",
                    options=["Cleaned academic text", "Raw PyMuPDF text"],
                    default="Cleaned academic text",
                    required=True,
                    key="extraction_text_mode",
                )
            page_obj = active.pages[page_num - 1]
            displayed_text = (
                page_obj.clean_text if text_mode == "Cleaned academic text" else page_obj.raw_text
            )
            st.caption(
                f"Page {page_obj.page_number} · {page_obj.word_count:,} words · "
                f"{page_obj.char_count:,} characters"
            )
            with st.container(border=True, height=360):
                st.text(displayed_text or "(This page contains no extractable text.)")

    if tab_preprocess.open:
        with tab_preprocess:
            st.caption(
                "Inspect how Module 2 prepares extracted text using regex normalization, "
                "stopword removal, keyword filtering, and academic sentence tokenization."
            )
            include_refs = st.toggle(
                "Include reference/appendix sections in sentence table",
                value=False,
                key="extraction_include_refs_toggle",
            )
            records = cached_sentence_records(
                st.session_state.active_pdf_hash,
                not include_refs,
                active,
            )
            sample_slice = " ".join(r.text for r in records[:3]) if records else active.full_text[:600]
            col_before, col_after = st.columns(2, gap="medium")
            with col_before.container(border=True, height="stretch"):
                st.markdown("**1. Tokenized academic sentences (sample)**")
                st.write(sample_slice)
            with col_after.container(border=True, height="stretch"):
                st.markdown("**2. Regex-cleaned & normalized text**")
                st.code(clean_text(sample_slice), language="text")

            kw_list = extract_keywords(active.analysis_text)[:16]
            if kw_list:
                st.markdown("**3. Extracted keywords (stopwords removed)**")
                st.markdown(" ".join(f":blue-badge[{kw}]" for kw in kw_list))

            st.markdown(f"**4. Clean tokenized sentence index ({len(records)} sentences)**")
            sent_df = pd.DataFrame(
                [
                    {
                        "#": r.index,
                        "Page": r.page_number,
                        "Section": r.section_heading,
                        "Words": r.word_count,
                        "Sentence": r.text,
                    }
                    for r in records
                ]
            )
            st.dataframe(
                sent_df,
                hide_index=True,
                height=300,
                width="stretch",
                alt="Table of clean tokenized sentences with page number, section, and word count",
            )

    if tab_export.open:
        with tab_export:
            clean_txt = build_extracted_txt(active, use_clean=True)
            raw_txt = build_extracted_txt(active, use_clean=False)
            base_stem = active.filename.rsplit(".", 1)[0]

            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                st.download_button(
                    "Download cleaned text (.txt)",
                    data=clean_txt,
                    file_name=f"{base_stem}_extracted_clean.txt",
                    mime="text/plain",
                    type="primary",
                    icon=":material/download:",
                    key="extraction_download_clean",
                    width="stretch",
                )
            with dl_col2:
                st.download_button(
                    "Download raw text (.txt)",
                    data=raw_txt,
                    file_name=f"{base_stem}_extracted_raw.txt",
                    mime="text/plain",
                    icon=":material/download:",
                    key="extraction_download_raw",
                    width="stretch",
                )

            with st.container(border=True, height=380):
                st.text(clean_txt)
