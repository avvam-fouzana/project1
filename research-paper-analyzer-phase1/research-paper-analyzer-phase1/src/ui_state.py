"""Shared session state, cached NLP helpers, and UI utility components for Phase I."""

from __future__ import annotations

import hashlib
from pathlib import Path
import streamlit as st

from src.pdf_extractor import ExtractedPDF, PDFExtractionError, extract_text_from_pdf
from src.question_answering import QuestionSearchResult, find_answers_in_paper
from src.text_preprocessor import SentenceRecord, get_top_keyword_frequencies, tokenize_extracted_pdf
from src.text_summarizer import SummaryResult, summarize_text

SAMPLE_PAPERS_DIR = Path(__file__).resolve().parent.parent / "sample_papers"


def init_session_state() -> None:
    """Initialize global Phase I session state keys in one place."""
    if "active_pdf" not in st.session_state:
        st.session_state.active_pdf = None
    if "active_pdf_hash" not in st.session_state:
        st.session_state.active_pdf_hash = ""
    if "active_source_label" not in st.session_state:
        st.session_state.active_source_label = ""
    if "qa_question_input" not in st.session_state:
        st.session_state.qa_question_input = ""
    if "qa_last_result" not in st.session_state:
        st.session_state.qa_last_result = None


def list_sample_papers() -> list[Path]:
    """Return sorted sample PDF paths bundled with the Phase I prototype."""
    if not SAMPLE_PAPERS_DIR.exists():
        return []
    return sorted(SAMPLE_PAPERS_DIR.glob("*.pdf"))


@st.cache_data(show_spinner=False, max_entries=16)
def cached_extract_pdf(file_bytes: bytes, filename: str) -> ExtractedPDF:
    """Cache PyMuPDF extraction and layout parsing by exact file bytes and filename."""
    return extract_text_from_pdf(file_bytes, filename=filename)


@st.cache_data(show_spinner=False, max_entries=32)
def cached_summarize(
    file_hash: str,
    length_option: str,
    exclude_noise_sections: bool,
    _extracted: ExtractedPDF,
) -> SummaryResult:
    """Cache TextRank + MMR summary per document hash and summarization options."""
    _ = file_hash
    return summarize_text(
        _extracted,
        length_option=length_option,
        exclude_noise_sections=exclude_noise_sections,
    )


@st.cache_data(show_spinner=False, max_entries=32)
def cached_sentence_records(
    file_hash: str,
    exclude_noise_sections: bool,
    _extracted: ExtractedPDF,
) -> list[SentenceRecord]:
    """Cache tokenized academic sentence records per document hash."""
    _ = file_hash
    return tokenize_extracted_pdf(
        _extracted,
        exclude_noise_sections=exclude_noise_sections,
        min_words=5,
    )


@st.cache_data(show_spinner=False, max_entries=32)
def cached_top_keywords(
    file_hash: str,
    top_n: int,
    analysis_text: str,
) -> list[tuple[str, int]]:
    """Cache keyword frequency computation per document hash."""
    _ = file_hash
    return get_top_keyword_frequencies(analysis_text, top_n=top_n)


def load_pdf_into_state(file_bytes: bytes, filename: str, source_label: str) -> ExtractedPDF:
    """Extract a PDF and store it as the active document in session state."""
    extracted = cached_extract_pdf(file_bytes, filename)
    digest = hashlib.sha256(file_bytes).hexdigest()
    if digest != st.session_state.active_pdf_hash:
        st.session_state.qa_last_result = None
    st.session_state.active_pdf = extracted
    st.session_state.active_pdf_hash = digest
    st.session_state.active_source_label = source_label
    return extracted


def load_sample_paper(sample_path: Path) -> ExtractedPDF:
    """Read and activate one of the bundled sample academic PDF files."""
    file_bytes = sample_path.read_bytes()
    return load_pdf_into_state(
        file_bytes=file_bytes,
        filename=sample_path.name,
        source_label="Bundled sample paper",
    )


def clear_active_pdf() -> None:
    """Reset active document state."""
    st.session_state.active_pdf = None
    st.session_state.active_pdf_hash = ""
    st.session_state.active_source_label = ""
    st.session_state.qa_last_result = None


def run_question_search(
    extracted: ExtractedPDF,
    question: str,
    top_k: int,
    min_similarity: float,
    exclude_noise_sections: bool = True,
) -> QuestionSearchResult:
    """Run TF-IDF cosine question search against the active ExtractedPDF."""
    return find_answers_in_paper(
        extracted,
        question=question,
        top_k=top_k,
        min_similarity=min_similarity,
        exclude_noise_sections=exclude_noise_sections,
    )


def build_extracted_txt(extracted: ExtractedPDF, use_clean: bool = True) -> str:
    """Format extracted PDF text as a clean downloadable TXT document (Module 1)."""
    header_lines = [
        f"Title: {extracted.detected_title}",
        f"Filename: {extracted.filename}",
        f"Pages: {extracted.page_count}",
        f"Words: {extracted.word_count}",
        f"Characters: {extracted.char_count}",
        "=" * 72,
        "",
    ]
    page_blocks: list[str] = []
    for page in extracted.pages:
        body = page.clean_text if use_clean else page.raw_text
        if body:
            page_blocks.append(f"[Page {page.page_number}]\n{body}")
    return "\n".join(header_lines) + "\n\n".join(page_blocks) + "\n"


def build_summary_txt(extracted: ExtractedPDF, summary: SummaryResult) -> str:
    """Format TextRank extractive summary as a clean downloadable TXT file."""
    lines = [
        f"Extractive Summary ({summary.length_option})",
        f"Paper Title: {extracted.detected_title}",
        f"Source File: {extracted.filename}",
        (
            f"Statistics: {summary.summary_word_count} / {summary.original_word_count} words "
            f"({summary.reduction_percent}% reduction), "
            f"{summary.selected_count} / {summary.total_sentences} sentences"
        ),
        f"Key Topics: {', '.join(summary.key_topics)}" if summary.key_topics else "Key Topics: N/A",
        "=" * 72,
        "",
        summary.summary_text,
        "",
        "Selected Sentences (with Page & Section Provenance):",
        "-" * 72,
    ]
    for idx, item in enumerate(summary.ranked_sentences, start=1):
        lines.append(
            f"{idx}. [Page {item.page_number} | {item.section_heading} | "
            f"TextRank {item.textrank_score:.4f}] {item.text}"
        )
    return "\n".join(lines) + "\n"


def render_empty_document_state(key_prefix: str) -> ExtractedPDF | None:
    """Render a clean inline uploader + sample paper picker when no PDF is loaded."""
    st.info(
        "Upload a text-based academic PDF or load one of the bundled sample papers to begin analysis.",
        icon=":material/upload_file:",
        title="No active research paper loaded",
    )

    upload_col, sample_col = st.columns(2, gap="medium")
    with upload_col.container(border=True, height="stretch"):
        st.subheader("Upload PDF document", icon=":material/picture_as_pdf:")
        st.caption("Text-based academic PDFs only. Processing stays 100% offline on your machine.")
        uploaded = st.file_uploader(
            "Select a PDF research paper",
            type=["pdf"],
            key=f"{key_prefix}_inline_uploader",
            label_visibility="collapsed",
        )
        if uploaded is not None:
            try:
                extracted = load_pdf_into_state(
                    uploaded.getvalue(),
                    uploaded.name,
                    "Uploaded PDF",
                )
                st.toast(f"Loaded '{extracted.filename}'", icon=":material/check_circle:")
                st.rerun()
            except PDFExtractionError as exc:
                st.error(str(exc), icon=":material/error:", title="PDF validation failed")

    with sample_col.container(border=True, height="stretch"):
        st.subheader("Load sample paper", icon=":material/library_books:")
        st.caption("Use one of the Phase I verification papers bundled in sample_papers/.")
        samples = list_sample_papers()
        if samples:
            selected_name = st.selectbox(
                "Sample paper",
                options=[p.name for p in samples],
                key=f"{key_prefix}_inline_sample_select",
                label_visibility="collapsed",
            )
            st.space("stretch")
            if st.button(
                "Load selected sample",
                key=f"{key_prefix}_inline_sample_btn",
                type="primary",
                icon=":material/play_arrow:",
                width="stretch",
            ):
                target = next(p for p in samples if p.name == selected_name)
                try:
                    extracted = load_sample_paper(target)
                    st.toast(f"Loaded '{extracted.filename}'", icon=":material/check_circle:")
                    st.rerun()
                except PDFExtractionError as exc:
                    st.error(str(exc), icon=":material/error:")
        else:
            st.caption("No sample PDFs found in sample_papers/.")

    return st.session_state.active_pdf
