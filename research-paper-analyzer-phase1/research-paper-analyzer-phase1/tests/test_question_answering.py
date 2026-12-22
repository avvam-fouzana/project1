"""Unit tests for TF-IDF + cosine question search (Module 2B)."""

from __future__ import annotations

from pathlib import Path
import pytest

from src.config import NO_RELEVANT_ANSWER_MESSAGE
from src.pdf_extractor import extract_text_from_pdf
from src.question_answering import QuestionSearchError, find_answers_in_paper

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_papers"


def test_question_search_finds_relevant_findings():
    sample = SAMPLE_DIR / "paper_1_ai_healthcare.pdf"
    extracted = extract_text_from_pdf(sample.read_bytes(), filename=sample.name)

    result = find_answers_in_paper(extracted, "Which algorithm achieved the highest accuracy?")
    assert result.found is True
    assert len(result.matches) >= 1
    assert "Random Forest" in result.matches[0].sentence or "88.5" in result.matches[0].sentence
    assert ":blue-background[**" in result.matches[0].highlighted_markdown
    assert result.matches[0].page_number == 2


def test_question_search_handles_unrelated_query_cleanly():
    sample = SAMPLE_DIR / "paper_1_ai_healthcare.pdf"
    extracted = extract_text_from_pdf(sample.read_bytes(), filename=sample.name)

    result = find_answers_in_paper(extracted, "What orbital velocity did the Mars rover achieve?")
    assert result.found is False
    assert result.matches == []
    assert result.message == NO_RELEVANT_ANSWER_MESSAGE


def test_question_search_rejects_empty_question():
    with pytest.raises(QuestionSearchError):
        find_answers_in_paper("Some valid academic text with enough words.", "   ")
