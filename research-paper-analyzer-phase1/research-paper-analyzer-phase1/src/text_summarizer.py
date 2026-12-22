"""Extractive research paper summarization using TF-IDF, TextRank, and MMR diversification."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.pdf_extractor import ExtractedPDF
from src.text_preprocessor import (
    SentenceRecord,
    clean_text,
    tokenize_extracted_pdf,
    tokenize_sentences,
)


class SummarizationError(Exception):
    """Raised when an extractive summary cannot be generated from the document."""


@dataclass(frozen=True)
class RankedSentence:
    """A single sentence selected by TextRank + MMR along with provenance and scores."""

    index: int
    text: str
    page_number: int
    section_heading: str
    section_type: str
    textrank_score: float
    score: float


@dataclass(frozen=True)
class SummaryResult:
    """Complete extractive summarization output, section breakdown, and statistics."""

    summary_text: str
    selected_sentences: list[str]
    ranked_sentences: list[RankedSentence]
    section_summaries: dict[str, list[RankedSentence]]
    key_topics: list[str]
    length_option: str
    total_sentences: int
    selected_count: int
    original_word_count: int
    summary_word_count: int
    reduction_percent: float


_LENGTH_SETTINGS: dict[str, tuple[float, int, int]] = {
    "Short": (0.22, 2, 5),
    "Medium": (0.36, 3, 9),
    "Long": (0.55, 5, 16),
}

_SECTION_SALIENCE_WEIGHTS: dict[str, float] = {
    "Abstract": 1.14,
    "Conclusion": 1.12,
    "Results": 1.10,
    "Methodology": 1.05,
    "Introduction": 1.02,
    "Related Work": 0.96,
    "Body": 1.00,
    "References / Appendix": 0.50,
}


def _target_sentence_count(total_sentences: int, length_option: str) -> int:
    """Compute how many sentences to extract for Short, Medium, or Long summaries."""
    if length_option not in _LENGTH_SETTINGS:
        valid = ", ".join(_LENGTH_SETTINGS.keys())
        raise SummarizationError(f"Invalid summary length '{length_option}'. Choose from: {valid}.")

    ratio, min_count, max_count = _LENGTH_SETTINGS[length_option]
    desired = round(total_sentences * ratio)
    bounded = max(min_count, min(max_count, desired))
    return min(total_sentences, bounded)


def _run_pagerank(similarity_matrix: np.ndarray, damping: float = 0.85) -> np.ndarray:
    """Apply PageRank-style iterative power ranking over a sentence similarity graph."""
    n = similarity_matrix.shape[0]
    if n == 0:
        return np.array([], dtype=float)
    if n == 1:
        return np.array([1.0], dtype=float)

    graph = similarity_matrix.copy()
    np.fill_diagonal(graph, 0.0)
    # Suppress ultra-weak edges that introduce graph noise on longer papers.
    if n >= 8:
        graph[graph < 0.04] = 0.0

    row_sums = graph.sum(axis=1, keepdims=True)
    transition = np.zeros_like(graph, dtype=float)
    non_zero = row_sums[:, 0] > 0
    transition[non_zero] = graph[non_zero] / row_sums[non_zero]
    if not np.all(non_zero):
        # Dangling sentences distribute rank uniformly across all sentences.
        transition[~non_zero] = 1.0 / n

    scores = np.full(n, 1.0 / n, dtype=float)
    teleport = (1.0 - damping) / n
    for _ in range(120):
        next_scores = teleport + damping * (transition.T @ scores)
        if np.abs(next_scores - scores).sum() < 1e-7:
            scores = next_scores
            break
        scores = next_scores

    return scores


def _build_tfidf_matrix(cleaned_sentences: list[str]):
    """Vectorize cleaned sentences using unigram+bigram TF-IDF with safe fallbacks."""
    configs = (
        {"stop_words": "english", "ngram_range": (1, 2), "sublinear_tf": True},
        {"stop_words": "english", "ngram_range": (1, 1), "sublinear_tf": True},
        {"stop_words": None, "ngram_range": (1, 1), "sublinear_tf": False},
    )
    last_exc: Exception | None = None
    for kwargs in configs:
        try:
            vectorizer = TfidfVectorizer(**kwargs)
            matrix = vectorizer.fit_transform(cleaned_sentences)
            if matrix.shape[1] > 0:
                return vectorizer, matrix
        except ValueError as exc:
            last_exc = exc
            continue
    raise SummarizationError(
        "Document does not contain enough valid tokens for TextRank summarization."
    ) from last_exc


def _extract_key_topics(vectorizer: TfidfVectorizer, tfidf_matrix, top_n: int = 8) -> list[str]:
    """Extract top non-overlapping keyphrases from the document TF-IDF matrix."""
    feature_names = vectorizer.get_feature_names_out()
    if len(feature_names) == 0:
        return []
    mean_scores = np.asarray(tfidf_matrix.mean(axis=0)).ravel()
    ranked_idx = np.argsort(-mean_scores)

    topics: list[str] = []
    for idx in ranked_idx:
        term = str(feature_names[idx]).strip()
        if len(term) <= 2 or term.isdigit():
            continue
        # Prefer diverse phrases not already absorbed by another selected bigram/unigram.
        if any(term == existing or (len(term.split()) == 1 and term in existing.split()) for existing in topics):
            continue
        topics.append(term)
        if len(topics) >= top_n:
            break
    return topics


def _select_with_mmr(
    salience_scores: np.ndarray,
    similarity_matrix: np.ndarray,
    target_count: int,
    lambda_param: float = 0.78,
) -> list[int]:
    """Select diverse high-salience sentences using Maximal Marginal Relevance (MMR)."""
    n = len(salience_scores)
    if target_count >= n:
        return list(range(n))

    selected: list[int] = [int(np.argmax(salience_scores))]
    candidates = [i for i in range(n) if i != selected[0]]

    while len(selected) < target_count and candidates:
        best_idx = candidates[0]
        best_mmr = float("-inf")
        for idx in candidates:
            max_sim_to_selected = max(float(similarity_matrix[idx, s]) for s in selected)
            mmr = lambda_param * float(salience_scores[idx]) - (1.0 - lambda_param) * max_sim_to_selected
            if mmr > best_mmr:
                best_mmr = mmr
                best_idx = idx
        selected.append(best_idx)
        candidates.remove(best_idx)

    return sorted(selected)


def _records_from_input(
    source: ExtractedPDF | str,
    exclude_noise_sections: bool = True,
) -> tuple[list[SentenceRecord], int]:
    """Convert either an ExtractedPDF or raw string into SentenceRecord objects."""
    if isinstance(source, ExtractedPDF):
        records = tokenize_extracted_pdf(
            source,
            exclude_noise_sections=exclude_noise_sections,
            min_words=5,
        )
        if not records:
            records = tokenize_extracted_pdf(
                source,
                exclude_noise_sections=False,
                min_words=2,
            )
        return records, source.word_count

    if not source or not source.strip():
        raise SummarizationError("No readable text is available to summarize.")

    raw_sentences = tokenize_sentences(source, min_words=5)
    if not raw_sentences:
        raw_sentences = tokenize_sentences(source, min_words=2)

    records = [
        SentenceRecord(
            index=idx + 1,
            text=sent,
            cleaned_text=clean_text(sent),
            page_number=1,
            section_heading="Document Body",
            section_type="Body",
            word_count=len(sent.split()),
        )
        for idx, sent in enumerate(raw_sentences)
    ]
    return records, len(source.split())


def summarize_text(
    paper_source: ExtractedPDF | str,
    length_option: str = "Medium",
    exclude_noise_sections: bool = True,
) -> SummaryResult:
    """Generate a coherent, non-redundant extractive summary using TextRank + MMR.

    Args:
        paper_source: Either an ExtractedPDF instance or plain paper text.
        length_option: One of 'Short', 'Medium', or 'Long'.
        exclude_noise_sections: Skip References/Bibliography/Appendix sections when True.

    Returns:
        SummaryResult containing ordered summary paragraphs, ranked sentences,
        section breakdown, extracted key topics, and word-reduction statistics.
    """
    records, original_words = _records_from_input(
        paper_source,
        exclude_noise_sections=exclude_noise_sections,
    )
    if not records:
        raise SummarizationError(
            "Not enough readable sentences were found in the document to generate a summary."
        )

    cleaned_sentences = [rec.cleaned_text or clean_text(rec.text) for rec in records]
    vectorizer, tfidf_matrix = _build_tfidf_matrix(cleaned_sentences)
    similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
    ranks = _run_pagerank(similarity_matrix)

    # Normalize TextRank scores to [0, 1] and apply academic section & length salience.
    max_rank = float(ranks.max()) if len(ranks) > 0 else 1.0
    norm_ranks = ranks / max_rank if max_rank > 0 else ranks

    adjusted_scores = np.zeros_like(norm_ranks, dtype=float)
    for i, rec in enumerate(records):
        sec_weight = _SECTION_SALIENCE_WEIGHTS.get(rec.section_type, 1.0)
        len_weight = 1.0
        if rec.word_count < 8:
            len_weight = 0.85
        elif rec.word_count > 60:
            len_weight = 0.88
        adjusted_scores[i] = float(norm_ranks[i]) * sec_weight * len_weight

    target_count = _target_sentence_count(len(records), length_option)
    top_indices = _select_with_mmr(adjusted_scores, similarity_matrix, target_count)

    ranked_sentences: list[RankedSentence] = []
    section_summaries: dict[str, list[RankedSentence]] = {}
    paragraph_groups: list[list[str]] = []
    last_section: str | None = None

    for idx in top_indices:
        rec = records[idx]
        item = RankedSentence(
            index=rec.index,
            text=rec.text,
            page_number=rec.page_number,
            section_heading=rec.section_heading,
            section_type=rec.section_type,
            textrank_score=round(float(ranks[idx]), 4),
            score=round(float(adjusted_scores[idx]), 4),
        )
        ranked_sentences.append(item)
        section_summaries.setdefault(rec.section_heading, []).append(item)

        if rec.section_heading != last_section:
            paragraph_groups.append([rec.text])
            last_section = rec.section_heading
        else:
            paragraph_groups[-1].append(rec.text)

    selected_sentences = [item.text for item in ranked_sentences]
    summary_body = "\n\n".join(" ".join(group) for group in paragraph_groups)
    summary_words = len(summary_body.split())
    reduction_pct = (
        round(max(0.0, (1.0 - (summary_words / original_words)) * 100.0), 1)
        if original_words > 0
        else 0.0
    )

    key_topics = _extract_key_topics(vectorizer, tfidf_matrix, top_n=8)

    return SummaryResult(
        summary_text=summary_body,
        selected_sentences=selected_sentences,
        ranked_sentences=ranked_sentences,
        section_summaries=section_summaries,
        key_topics=key_topics,
        length_option=length_option,
        total_sentences=len(records),
        selected_count=len(selected_sentences),
        original_word_count=original_words,
        summary_word_count=summary_words,
        reduction_percent=reduction_pct,
    )
