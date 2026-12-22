"""Document-based keyword and TF-IDF question search (information retrieval)."""

from __future__ import annotations

from dataclasses import dataclass
import html
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import NO_RELEVANT_ANSWER_MESSAGE
from src.pdf_extractor import ExtractedPDF
from src.text_preprocessor import (
    SentenceRecord,
    clean_text,
    extract_keywords,
    tokenize_extracted_pdf,
    tokenize_sentences,
)


class QuestionSearchError(Exception):
    """Raised when document question search cannot run due to invalid input."""


@dataclass(frozen=True)
class AnswerMatch:
    """A relevant sentence retrieved from the uploaded research paper."""

    sentence: str
    highlighted_markdown: str
    highlighted_html: str
    relevance_score: float
    relevance_percent: float
    matched_terms: list[str]
    sentence_index: int
    page_number: int
    section_heading: str


@dataclass(frozen=True)
class QuestionSearchResult:
    """Result of searching the paper for answers to a user's question."""

    question: str
    found: bool
    message: str
    matches: list[AnswerMatch]
    query_keywords: list[str]


_ACADEMIC_QUERY_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "objective": ("objective", "objectives", "aim", "purpose", "goal", "investigates", "proposes", "focuses"),
    "goal": ("goal", "objective", "aim", "purpose", "investigates", "proposes"),
    "methodology": ("methodology", "method", "methods", "approach", "preprocessing", "pipeline", "cross", "validation", "framework"),
    "method": ("method", "methods", "methodology", "approach", "technique", "techniques", "framework"),
    "findings": ("findings", "results", "result", "accuracy", "achieved", "outperforming", "performance", "demonstrates"),
    "results": ("results", "result", "findings", "accuracy", "achieved", "performance", "f1", "score"),
    "conclusion": ("conclusion", "conclusions", "conclude", "future", "work", "summary", "provides"),
    "future": ("future", "work", "will", "extend", "direction", "limitations"),
    "technique": ("technique", "techniques", "algorithm", "algorithms", "model", "models", "classifier", "classifiers"),
    "techniques": ("techniques", "technique", "algorithms", "algorithm", "models", "model", "classifiers", "classifier"),
    "algorithm": ("algorithm", "algorithms", "technique", "techniques", "model", "models", "classifier", "classifiers"),
    "algorithms": ("algorithms", "algorithm", "techniques", "technique", "models", "model", "classifiers", "classifier"),
    "model": ("model", "models", "classifier", "classifiers", "algorithm", "algorithms"),
    "models": ("models", "model", "classifiers", "classifier", "algorithms", "algorithm"),
    "highest": ("highest", "best", "outperforming", "strongest", "maximum", "top"),
    "best": ("best", "highest", "outperforming", "strongest", "maximum", "top"),
    "dataset": ("dataset", "data", "records", "profiles", "samples", "cohort", "attributes"),
    "performance": ("performance", "accuracy", "f1", "recall", "precision", "outperforming", "score"),
}


_LOW_SIGNAL_QUERY_WORDS = {
    "did", "does", "do", "was", "were", "is", "are", "been", "being",
    "can", "could", "would", "should", "will", "shall", "may", "might",
    "achieve", "achieved", "achieving", "obtain", "obtained", "give", "given",
    "make", "made", "show", "shown", "tell", "explain", "describe", "used", "use",
    "paper", "study", "work", "article", "document",
}


def _expand_query_tokens(keywords: list[str]) -> list[str]:
    """Expand recognized academic query keywords while preserving exact original tokens."""
    expanded: list[str] = []
    seen: set[str] = set()
    for token in keywords:
        candidates = (token, *_ACADEMIC_QUERY_EXPANSIONS.get(token, ()))
        for item in candidates:
            if item not in seen:
                seen.add(item)
                expanded.append(item)
    return expanded


def _split_query_groups(keywords: list[str]) -> list[tuple[str, ...]]:
    """Group each domain query keyword with its academic synonyms for concept-coverage checks."""
    groups: list[tuple[str, ...]] = []
    for token in keywords:
        if token in _LOW_SIGNAL_QUERY_WORDS:
            continue
        groups.append((token, *_ACADEMIC_QUERY_EXPANSIONS.get(token, ())))
    return groups


def _highlight_sentence_markdown(sentence: str, matched_terms: list[str]) -> str:
    """Highlight matched keywords using native Streamlit Markdown colored backgrounds."""
    if not matched_terms:
        return sentence
    sorted_terms = sorted(set(matched_terms), key=len, reverse=True)
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(term) for term in sorted_terms) + r")\b",
        flags=re.IGNORECASE,
    )
    return pattern.sub(r":blue-background[**\1**]", sentence)


def _highlight_sentence_html(sentence: str, matched_terms: list[str]) -> str:
    """Escape HTML in sentence text and highlight matched terms with <mark> tags."""
    escaped = html.escape(sentence)
    if not matched_terms:
        return escaped
    sorted_terms = sorted(set(matched_terms), key=len, reverse=True)
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(term) for term in sorted_terms) + r")\b",
        flags=re.IGNORECASE,
    )
    return pattern.sub(r"<mark>\1</mark>", escaped)


def _records_for_search(
    source: ExtractedPDF | str,
    exclude_noise_sections: bool = True,
) -> list[SentenceRecord]:
    """Build SentenceRecord list from an ExtractedPDF or raw text."""
    if isinstance(source, ExtractedPDF):
        records = tokenize_extracted_pdf(
            source,
            exclude_noise_sections=exclude_noise_sections,
            min_words=4,
        )
        if not records:
            records = tokenize_extracted_pdf(source, exclude_noise_sections=False, min_words=2)
        return records

    if not source or not source.strip():
        raise QuestionSearchError("No readable paper text is available to search.")

    sentences = tokenize_sentences(source, min_words=4)
    if not sentences:
        sentences = tokenize_sentences(source, min_words=2)

    return [
        SentenceRecord(
            index=idx + 1,
            text=sent,
            cleaned_text=clean_text(sent),
            page_number=1,
            section_heading="Document Body",
            section_type="Body",
            word_count=len(sent.split()),
        )
        for idx, sent in enumerate(sentences)
    ]


def find_answers_in_paper(
    paper_source: ExtractedPDF | str,
    question: str,
    top_k: int = 3,
    min_similarity: float = 0.08,
    exclude_noise_sections: bool = True,
) -> QuestionSearchResult:
    """Find the most relevant sentences in a research paper for a user question.

    Uses keyword preprocessing, TF-IDF vectorization, and cosine similarity
    ranking without any generative AI model or external API.
    """
    cleaned_question = question.strip()
    if not cleaned_question:
        raise QuestionSearchError("Please enter a question to search inside the paper.")

    records = _records_for_search(paper_source, exclude_noise_sections=exclude_noise_sections)
    if not records:
        raise QuestionSearchError("Not enough sentences were found in the paper to search.")

    query_keywords = [
        kw for kw in extract_keywords(cleaned_question, include_academic_fillers=True)
        if kw not in {"did", "does", "do", "was", "were"}
    ]
    if not query_keywords:
        return QuestionSearchResult(
            question=cleaned_question,
            found=False,
            message=NO_RELEVANT_ANSWER_MESSAGE,
            matches=[],
            query_keywords=[],
        )

    concept_groups = _split_query_groups(query_keywords)
    expanded_terms = _expand_query_tokens(
        [g[0] for g in concept_groups] if concept_groups else query_keywords
    )
    expanded_query_text = " ".join(expanded_terms)
    cleaned_sentences = [rec.cleaned_text or clean_text(rec.text) for rec in records]

    sentence_matrix = None
    vectorizer = None
    for kwargs in (
        {"stop_words": "english", "ngram_range": (1, 1), "sublinear_tf": True},
        {"stop_words": "english", "ngram_range": (1, 1), "sublinear_tf": False},
        {"stop_words": None, "ngram_range": (1, 1), "sublinear_tf": False},
    ):
        try:
            vec = TfidfVectorizer(**kwargs)
            mat = vec.fit_transform(cleaned_sentences)
            if mat.shape[1] > 0:
                vectorizer = vec
                sentence_matrix = mat
                break
        except ValueError:
            continue

    if vectorizer is None or sentence_matrix is None:
        return QuestionSearchResult(
            question=cleaned_question,
            found=False,
            message=NO_RELEVANT_ANSWER_MESSAGE,
            matches=[],
            query_keywords=query_keywords,
        )

    query_vector = vectorizer.transform([expanded_query_text])
    scores = cosine_similarity(query_vector, sentence_matrix).ravel()

    ranked_indices = scores.argsort()[::-1]
    matches: list[AnswerMatch] = []

    for idx in ranked_indices:
        score = float(scores[idx])
        if score < min_similarity:
            continue

        rec = records[int(idx)]
        sentence_tokens = set((rec.cleaned_text or clean_text(rec.text)).split())
        matched_terms = [term for term in expanded_terms if term in sentence_tokens]
        if not matched_terms:
            continue

        # Prevent false-positive hits when a multi-term query only matches a single stray term.
        if len(concept_groups) >= 2:
            matched_concepts = sum(
                1 for group in concept_groups if any(term in sentence_tokens for term in group)
            )
            min_required_concepts = 2 if len(concept_groups) >= 3 else 1
            if matched_concepts < min_required_concepts:
                continue

        relevance_pct = round(min(max(score * 100.0, 0.0), 100.0), 1)
        matches.append(
            AnswerMatch(
                sentence=rec.text,
                highlighted_markdown=_highlight_sentence_markdown(rec.text, matched_terms),
                highlighted_html=_highlight_sentence_html(rec.text, matched_terms),
                relevance_score=round(score, 4),
                relevance_percent=relevance_pct,
                matched_terms=matched_terms,
                sentence_index=rec.index,
                page_number=rec.page_number,
                section_heading=rec.section_heading,
            )
        )
        if len(matches) >= top_k:
            break

    if not matches:
        return QuestionSearchResult(
            question=cleaned_question,
            found=False,
            message=NO_RELEVANT_ANSWER_MESSAGE,
            matches=[],
            query_keywords=query_keywords,
        )

    return QuestionSearchResult(
        question=cleaned_question,
        found=True,
        message=f"Found {len(matches)} relevant sentence(s) matching your query.",
        matches=matches,
        query_keywords=query_keywords,
    )
