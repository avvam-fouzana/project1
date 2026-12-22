"""Unit tests for TextRank + MMR extractive summarization (Module 2A)."""

from __future__ import annotations

from pathlib import Path
import pytest

from src.pdf_extractor import extract_text_from_pdf
from src.text_summarizer import SummarizationError, summarize_text

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_papers"


def test_summary_lengths_scale_and_preserve_order():
    sample = SAMPLE_DIR / "paper_1_ai_healthcare.pdf"
    extracted = extract_text_from_pdf(sample.read_bytes(), filename=sample.name)

    short = summarize_text(extracted, length_option="Short")
    medium = summarize_text(extracted, length_option="Medium")
    long_sum = summarize_text(extracted, length_option="Long")

    assert short.selected_count <= medium.selected_count <= long_sum.selected_count
    assert short.summary_word_count < long_sum.summary_word_count
    assert short.reduction_percent > long_sum.reduction_percent

    indices = [item.index for item in medium.ranked_sentences]
    assert indices == sorted(indices)
    assert len(medium.key_topics) >= 3
    # Confirm clean sentences without glued section titles
    for sent in medium.selected_sentences:
        assert not sent.startswith(("Abstract ", "1. Introduction ", "2. Methodology "))


def test_summary_invalid_inputs():
    with pytest.raises(SummarizationError):
        summarize_text("", length_option="Medium")

    with pytest.raises(SummarizationError, match="Invalid summary length"):
        summarize_text("Sentence one has several valid words here. Sentence two also has words.", length_option="Extra")
