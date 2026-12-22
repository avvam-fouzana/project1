"""Unit tests for regex preprocessing and academic sentence tokenization."""

from __future__ import annotations

from pathlib import Path
from src.pdf_extractor import extract_text_from_pdf
from src.text_preprocessor import (
    clean_text,
    extract_keywords,
    tokenize_extracted_pdf,
    tokenize_sentences,
)

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_papers"


def test_clean_text_removes_urls_citations_and_punctuation():
    raw = "See Smith et al. [1, 2] at https://example.org/paper for 88.5% accuracy!"
    cleaned = clean_text(raw)
    assert "https" not in cleaned
    assert "1" not in cleaned.split()
    assert cleaned == "see smith et al at for 88 5 accuracy"


def test_tokenize_sentences_protects_abbreviations_and_decimals():
    text = (
        "1. Introduction\n"
        "Smith et al. proposed a model (e.g., Random Forest) achieving 88.5% accuracy. "
        "Fig. 1 illustrates the pipeline clearly."
    )
    sentences = tokenize_sentences(text, min_words=4)
    assert len(sentences) == 2
    assert not sentences[0].startswith("1. Introduction")
    assert "et al." in sentences[0]
    assert "88.5%" in sentences[0]
    assert sentences[1].startswith("Fig. 1")


def test_tokenize_extracted_pdf_excludes_headings_from_sentences():
    sample = SAMPLE_DIR / "paper_1_ai_healthcare.pdf"
    extracted = extract_text_from_pdf(sample.read_bytes(), filename=sample.name)
    records = tokenize_extracted_pdf(extracted, exclude_noise_sections=True)

    assert len(records) >= 10
    for rec in records:
        assert not rec.text.startswith(("Abstract ", "1. Introduction ", "2. Methodology ", "4. Conclusion "))
        assert rec.page_number in (1, 2)


def test_extract_keywords_removes_stopwords_and_duplicates():
    kws = extract_keywords("Machine learning models for machine learning diagnosis of heart disease")
    assert kws == ["machine", "learning", "models", "diagnosis", "heart", "disease"]
