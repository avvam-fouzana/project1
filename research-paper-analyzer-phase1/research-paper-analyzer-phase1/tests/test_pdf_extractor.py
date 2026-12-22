"""Unit tests for layout-aware PDF extraction (Module 1)."""

from __future__ import annotations

from pathlib import Path
import pymupdf
import pytest

from src.pdf_extractor import PDFExtractionError, extract_text_from_pdf

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_papers"


def _make_pdf_bytes(pages: list[str], title: str = "") -> bytes:
    doc = pymupdf.open()
    if title:
        doc.set_metadata({"title": title})
    for text in pages:
        page = doc.new_page()
        page.insert_text((50, 60), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def test_extract_sample_paper_success():
    sample = SAMPLE_DIR / "paper_1_ai_healthcare.pdf"
    extracted = extract_text_from_pdf(sample.read_bytes(), filename=sample.name)

    assert extracted.filename == sample.name
    assert extracted.page_count == 2
    assert extracted.word_count > 150
    assert "Heart Disease" in extracted.detected_title
    headings = [s.heading for s in extracted.sections]
    assert any("Abstract" in h for h in headings)
    assert any("Methodology" in h for h in headings)
    assert any("Conclusion" in h for h in headings)


def test_hyphenation_and_header_footer_cleanup():
    page1 = (
        "Journal Header 2026\n\n"
        "Abstract\n"
        "This study investigates cardio-\nvascular screening using machine learning.\n\n"
        "Page 1 of 2"
    )
    page2 = (
        "Journal Header 2026\n\n"
        "1. Conclusion\n"
        "Accurate early diagnosis reduces clinical complications.\n\n"
        "Page 2 of 2"
    )
    pdf_bytes = _make_pdf_bytes([page1, page2], title="Cardiovascular Screening Study")
    extracted = extract_text_from_pdf(pdf_bytes, filename="study.pdf")

    assert "cardiovascular" in extracted.full_text
    assert "cardio- vascular" not in extracted.full_text
    assert "Journal Header 2026" not in extracted.full_text
    assert "Page 1 of 2" not in extracted.full_text


def test_rejects_empty_non_pdf_and_image_only_documents():
    with pytest.raises(PDFExtractionError, match="empty"):
        extract_text_from_pdf(b"", filename="empty.pdf")

    with pytest.raises(PDFExtractionError, match="Unsupported"):
        extract_text_from_pdf(b"not a pdf", filename="notes.txt")

    blank_doc = pymupdf.open()
    blank_doc.new_page()
    blank_bytes = blank_doc.tobytes()
    blank_doc.close()
    with pytest.raises(PDFExtractionError, match="No extractable text"):
        extract_text_from_pdf(blank_bytes, filename="scanned.pdf")
