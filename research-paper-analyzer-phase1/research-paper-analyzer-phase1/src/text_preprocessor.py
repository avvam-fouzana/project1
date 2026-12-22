"""Academic text cleaning, regex normalization, keyword extraction, and sentence tokenization."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
import unicodedata
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.pdf_extractor import DocumentSection, ExtractedPDF


@dataclass(frozen=True)
class SentenceRecord:
    """A single tokenized academic sentence with provenance metadata."""

    index: int
    text: str
    cleaned_text: str
    page_number: int
    section_heading: str
    section_type: str
    word_count: int


_ABBREVIATION_PATTERNS = [
    r"\bet\s+al\.",
    r"\be\.g\.",
    r"\bi\.e\.",
    r"\bvs\.",
    r"\betc\.",
    r"\bapprox\.",
    r"\bfig\.",
    r"\bfigs\.",
    r"\btab\.",
    r"\beq\.",
    r"\beqs\.",
    r"\bsec\.",
    r"\bsecs\.",
    r"\bref\.",
    r"\brefs\.",
    r"\bno\.",
    r"\bvol\.",
    r"\bpp\.",
    r"\bp\.",
    r"\bdr\.",
    r"\bprof\.",
    r"\bmr\.",
    r"\bms\.",
    r"\bmrs\.",
    r"\binc\.",
    r"\bltd\.",
    r"\bu\.s\.",
]

_ABBREV_RE = re.compile("(" + "|".join(_ABBREVIATION_PATTERNS) + ")", flags=re.IGNORECASE)
_DECIMAL_RE = re.compile(r"(?<=\d)\.(?=\d)")
_INITIAL_RE = re.compile(r"\b([A-Z])\.(?=\s+[A-Z])")
_DOT_PLACEHOLDER = "\u2063"

_INLINE_CITATION_RE = re.compile(r"\[(?:\d+(?:\s*[-–,]\s*\d+)*)\]")
_URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", flags=re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")

_ACADEMIC_STOP_EXTRA = {
    "et", "al", "fig", "figure", "table", "section", "paper", "study",
    "using", "used", "based", "proposed", "approach", "results", "show",
}

_STANDALONE_HEADING_RE = re.compile(
    r"^(?:"
    r"(?:[IVXLCDM]+|\d+(?:\.\d+)*)[.)]?\s+[A-Za-z][A-Za-z0-9\s,&:/\-]{1,75}"
    r"|"
    r"(?:abstract|keywords?|index terms|introduction|background|related work|"
    r"literature review|methodology|materials and methods|results?(?:\s+and\s+discussion)?|"
    r"discussion|evaluation|conclusion[s]?|future work|references|bibliography|acknowledg(?:e)?ments?)"
    r")$",
    flags=re.IGNORECASE,
)


def clean_text(text: str) -> str:
    """Normalize text via regex: lowercase, strip URLs/citations/punctuation, collapse spaces."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = _URL_RE.sub(" ", normalized)
    normalized = _EMAIL_RE.sub(" ", normalized)
    normalized = _INLINE_CITATION_RE.sub(" ", normalized)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", normalized)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def extract_keywords(text: str, include_academic_fillers: bool = False) -> list[str]:
    """Return ordered unique non-stopword alphanumeric tokens from text."""
    cleaned = clean_text(text)
    if not cleaned:
        return []

    stop_words = set(ENGLISH_STOP_WORDS)
    if not include_academic_fillers:
        stop_words |= _ACADEMIC_STOP_EXTRA

    keywords: list[str] = []
    seen: set[str] = set()
    for token in cleaned.split():
        if len(token) <= 1 or token.isdigit() or token in stop_words or token in seen:
            continue
        seen.add(token)
        keywords.append(token)
    return keywords


def get_top_keyword_frequencies(text: str, top_n: int = 12) -> list[tuple[str, int]]:
    """Return the most frequent meaningful non-stopword terms in the paper."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    stop_words = set(ENGLISH_STOP_WORDS) | _ACADEMIC_STOP_EXTRA
    counts = Counter(
        tok for tok in cleaned.split()
        if len(tok) > 2 and not tok.isdigit() and tok not in stop_words
    )
    return counts.most_common(top_n)


def _strip_heading_prefix(paragraph: str) -> str:
    """Remove standalone short PDF section heading lines preceding paragraph body text."""
    lines = [line.strip() for line in paragraph.split("\n") if line.strip()]
    while lines:
        first_line = lines[0]
        if _STANDALONE_HEADING_RE.match(first_line) or (
            len(first_line.split()) <= 7 and not first_line.endswith((".", "!", "?")) and len(lines) > 1
        ):
            lines = lines[1:]
        else:
            break
    return " ".join(lines)


def _protect_dots(text: str) -> str:
    """Temporarily mask non-sentence periods (abbreviations, decimals, initials)."""
    protected = _DECIMAL_RE.sub(_DOT_PLACEHOLDER, text)
    protected = _INITIAL_RE.sub(lambda m: f"{m.group(1)}{_DOT_PLACEHOLDER}", protected)
    protected = _ABBREV_RE.sub(lambda m: m.group(0).replace(".", _DOT_PLACEHOLDER), protected)
    return protected


def _restore_dots(text: str) -> str:
    """Restore masked periods after sentence boundary splitting."""
    return text.replace(_DOT_PLACEHOLDER, ".")


def _is_valid_academic_sentence(sentence: str, min_words: int) -> bool:
    """Filter out citation lines, URLs, pure headings, and non-prose fragments."""
    words = sentence.split()
    if len(words) < min_words:
        return False
    # Reject standalone reference entries like "[1] J. Doe, IEEE..."
    if re.match(r"^\[\d+\]\s", sentence):
        return False
    # Reject lines dominated by URLs/emails/DOI
    if _URL_RE.search(sentence) and len(words) <= 8:
        return False
    if sentence.lower().startswith(("doi:", "isbn:", "issn:", "copyright", "©", "keywords:", "index terms:")):
        return False
    # Must contain mostly alphabetic words (avoid table number rows)
    alpha_words = sum(1 for w in words if re.search(r"[A-Za-z]{2,}", w))
    if alpha_words < max(3, min_words - 1):
        return False
    return True


def _split_paragraph_sentences(paragraph: str, min_words: int = 5) -> list[str]:
    """Split a clean prose paragraph into polished academic sentences."""
    collapsed = re.sub(r"\s+", " ", paragraph).strip()
    if not collapsed:
        return []
    # Tidy stray spaces before punctuation.
    collapsed = re.sub(r"\s+([,.;:!?])", r"\1", collapsed)
    protected = _protect_dots(collapsed)
    raw_parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'\[\u201c])", protected)
    results: list[str] = []
    for part in raw_parts:
        candidate = _restore_dots(part).strip()
        if _is_valid_academic_sentence(candidate, min_words=min_words):
            results.append(candidate)
    return results


def tokenize_sentences(text: str, min_words: int = 5) -> list[str]:
    """Split extracted document text into clean candidate sentences preserving order."""
    if not text or not text.strip():
        return []

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", normalized) if p.strip()]

    sentences: list[str] = []
    seen: set[str] = set()

    for paragraph in paragraphs:
        body = _strip_heading_prefix(paragraph)
        for candidate in _split_paragraph_sentences(body, min_words=min_words):
            key = clean_text(candidate)
            if key and key not in seen:
                seen.add(key)
                sentences.append(candidate)

    return sentences


def tokenize_extracted_pdf(
    extracted: ExtractedPDF,
    exclude_noise_sections: bool = True,
    min_words: int = 5,
) -> list[SentenceRecord]:
    """Tokenize an ExtractedPDF into sentences tagged with page number and section context."""
    sections: list[DocumentSection] = [
        sec for sec in extracted.sections
        if not (exclude_noise_sections and sec.is_reference_or_noise)
    ]
    if not sections:
        sections = extracted.sections

    records: list[SentenceRecord] = []
    seen: set[str] = set()

    for sec in sections:
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", sec.text) if p.strip()]
        for para in paragraphs:
            for candidate in _split_paragraph_sentences(para, min_words=min_words):
                # Skip exact repeat of paper title
                if clean_text(candidate) == clean_text(extracted.detected_title):
                    continue
                cleaned = clean_text(candidate)
                if not cleaned or cleaned in seen:
                    continue
                seen.add(cleaned)
                records.append(
                    SentenceRecord(
                        index=len(records) + 1,
                        text=candidate,
                        cleaned_text=cleaned,
                        page_number=sec.page_start,
                        section_heading=sec.heading,
                        section_type=sec.canonical_type,
                        word_count=len(candidate.split()),
                    )
                )

    return records
