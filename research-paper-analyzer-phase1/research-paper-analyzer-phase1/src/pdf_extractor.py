"""Layout-aware PDF text extraction and academic structure parsing using PyMuPDF."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
import statistics
import unicodedata
import pymupdf


class PDFExtractionError(Exception):
    """Raised when a PDF file cannot be read or contains no extractable text."""


@dataclass(frozen=True)
class PageContent:
    """Extracted text and counts for a single PDF page."""

    page_number: int
    raw_text: str
    clean_text: str
    word_count: int
    char_count: int


@dataclass(frozen=True)
class DocumentSection:
    """A logical section detected in the research paper."""

    heading: str
    canonical_type: str
    page_start: int
    text: str
    word_count: int
    is_reference_or_noise: bool


@dataclass(frozen=True)
class ExtractedPDF:
    """Complete structured output of Phase I PDF extraction."""

    filename: str
    detected_title: str
    page_count: int
    pages: list[PageContent]
    sections: list[DocumentSection]
    full_text: str
    analysis_text: str
    raw_full_text: str
    word_count: int
    char_count: int
    reading_time_minutes: int
    excluded_noise_sections: list[str]
    metadata: dict[str, str]


_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u00a0": " ",
    "\u200b": "",
    "\ufeff": "",
}

_PAGE_NUMBER_RE = re.compile(
    r"^(?:page\s*)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?$",
    flags=re.IGNORECASE,
)

_ACADEMIC_HEADING_RE = re.compile(
    r"^(?:"
    r"(?:[IVXLCDM]+|\d+(?:\.\d+)*)[.)]?\s+[A-Za-z][A-Za-z0-9\s,&:/\-]{1,75}"
    r"|"
    r"(?:abstract|keywords?|index terms|introduction|background|related work|"
    r"literature review|problem statement|methodology|materials and methods|"
    r"proposed (?:system|methodology|method|framework|architecture)|"
    r"experimental setup|experiments?|implementation|results?(?:\s+and\s+discussion)?|"
    r"discussion|evaluation|performance analysis|limitations?|conclusion[s]?|"
    r"future work|acknowledg(?:e)?ments?|references|bibliography|works cited|appendix(?:\s+[a-z0-9]+)?)"
    r")$",
    flags=re.IGNORECASE,
)

_NOISE_HEADING_RE = re.compile(
    r"^(?:\d+[.)]?\s*)?(?:references|bibliography|works cited|acknowledg(?:e)?ments?|appendix(?:\s+[a-z0-9]+)?)$",
    flags=re.IGNORECASE,
)


def _replace_ligatures(text: str) -> str:
    """Normalize common PDF ligatures and invisible whitespace characters."""
    normalized = unicodedata.normalize("NFKC", text)
    for src, dst in _LIGATURES.items():
        normalized = normalized.replace(src, dst)
    # Remove soft hyphenation characters inserted by PDF typesetters.
    normalized = normalized.replace("\u00ad", "")
    return normalized


def _normalize_boilerplate_key(line: str) -> str:
    """Normalize digits in a header/footer candidate line to detect repeated boilerplate."""
    collapsed = re.sub(r"\s+", " ", line.strip().lower())
    return re.sub(r"\d+", "#", collapsed)


def _canonical_section_type(heading: str) -> str:
    """Map an arbitrary heading string into a canonical academic section role."""
    low = heading.lower()
    if "abstract" in low:
        return "Abstract"
    if any(k in low for k in ("introduction", "background", "overview", "problem statement")):
        return "Introduction"
    if any(k in low for k in ("related work", "literature")):
        return "Related Work"
    if any(k in low for k in ("method", "approach", "architecture", "system", "framework", "dataset", "implementation")):
        return "Methodology"
    if any(k in low for k in ("result", "experiment", "evaluation", "discussion", "finding", "performance")):
        return "Results"
    if any(k in low for k in ("conclusion", "future work", "summary")):
        return "Conclusion"
    if _NOISE_HEADING_RE.match(low):
        return "References / Appendix"
    return "Body"


def _is_heading_line(
    line_text: str,
    max_font_size: float,
    is_bold: bool,
    median_font_size: float,
) -> bool:
    """Determine whether a single extracted line is a standalone section heading."""
    stripped = line_text.strip()
    if not stripped or len(stripped) > 90:
        return False
    words = stripped.split()
    if len(words) > 10:
        return False
    # Reject sentences ending in normal punctuation unless it's e.g. "1. Introduction"
    if stripped.endswith((".", "!", "?", ";", ",")):
        return False
    if _ACADEMIC_HEADING_RE.match(stripped):
        return True
    # Larger or bold short standalone lines without terminal punctuation
    if median_font_size > 0 and max_font_size >= median_font_size * 1.14 and len(words) <= 8:
        return True
    if is_bold and len(words) <= 6 and stripped[0].isalnum():
        return True
    return False


def _order_page_blocks(blocks: list[dict], page_width: float) -> list[dict]:
    """Order text blocks cleanly for both single-column and two-column academic PDFs."""
    text_blocks = [
        b for b in blocks
        if b.get("type") == 0 and any(
            "".join(span.get("text", "") for span in line.get("spans", [])).strip()
            for line in b.get("lines", [])
        )
    ]
    if len(text_blocks) <= 2 or page_width <= 0:
        return sorted(text_blocks, key=lambda b: (round(b["bbox"][1], 1), b["bbox"][0]))

    mid = page_width * 0.5
    margin = page_width * 0.04
    left_blocks: list[dict] = []
    right_blocks: list[dict] = []
    spanning_blocks: list[dict] = []

    for b in text_blocks:
        x0, _, x1, _ = b["bbox"]
        if x1 <= mid + margin:
            left_blocks.append(b)
        elif x0 >= mid - margin:
            right_blocks.append(b)
        else:
            spanning_blocks.append(b)

    left_chars = sum(
        len("".join(s.get("text", "") for l in b.get("lines", []) for s in l.get("spans", [])))
        for b in left_blocks
    )
    right_chars = sum(
        len("".join(s.get("text", "") for l in b.get("lines", []) for s in l.get("spans", [])))
        for b in right_blocks
    )

    # Treat as two-column only when both columns hold substantial text.
    if len(left_blocks) >= 2 and len(right_blocks) >= 2 and left_chars >= 120 and right_chars >= 120:
        col_top_y = min(
            min(b["bbox"][1] for b in left_blocks),
            min(b["bbox"][1] for b in right_blocks),
        )
        top_span = sorted(
            [b for b in spanning_blocks if b["bbox"][3] <= col_top_y + 10],
            key=lambda b: (b["bbox"][1], b["bbox"][0]),
        )
        bottom_span = sorted(
            [b for b in spanning_blocks if b["bbox"][3] > col_top_y + 10],
            key=lambda b: (b["bbox"][1], b["bbox"][0]),
        )
        left_sorted = sorted(left_blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))
        right_sorted = sorted(right_blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))
        return top_span + left_sorted + right_sorted + bottom_span

    return sorted(text_blocks, key=lambda b: (round(b["bbox"][1], 1), b["bbox"][0]))


def _extract_block_lines(block: dict) -> list[tuple[str, float, bool, tuple[float, float, float, float]]]:
    """Extract (text, max_font_size, is_bold, bbox) tuples for every line in a block."""
    results: list[tuple[str, float, bool, tuple[float, float, float, float]]] = []
    for line in block.get("lines", []):
        spans = line.get("spans", [])
        raw = "".join(span.get("text", "") for span in spans)
        cleaned = _replace_ligatures(raw).strip()
        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        if not cleaned:
            continue
        sizes = [float(span.get("size", 0.0)) for span in spans if span.get("text", "").strip()]
        max_size = max(sizes) if sizes else 0.0
        bold_chars = sum(
            len(span.get("text", "").strip())
            for span in spans
            if (int(span.get("flags", 0)) & 16) or "bold" in str(span.get("font", "")).lower()
        )
        total_chars = max(1, sum(len(span.get("text", "").strip()) for span in spans))
        is_bold = (bold_chars / total_chars) >= 0.7
        bbox = tuple(float(v) for v in line.get("bbox", block.get("bbox", (0, 0, 0, 0))))
        results.append((cleaned, max_size, is_bold, bbox))
    return results


def _append_wrapped_line(buffer: str, next_line: str) -> str:
    """Join wrapped PDF lines cleanly while repairing end-of-line hyphenation."""
    if not buffer:
        return next_line
    # Rejoin broken hyphenated words like "cardio-\nvascular" -> "cardiovascular".
    if re.search(r"[A-Za-z]{2,}-$", buffer) and re.match(r"^[a-z]{2,}", next_line):
        return buffer[:-1] + next_line
    return f"{buffer} {next_line}"


def _detect_title(
    first_page_lines: list[tuple[str, float, bool, tuple[float, float, float, float]]],
    metadata_title: str,
    filename: str,
) -> str:
    """Infer the research paper's title from largest page-1 typography or metadata."""
    candidates = [
        (text, size, bbox[1])
        for text, size, _, bbox in first_page_lines[:15]
        if not _PAGE_NUMBER_RE.match(text)
        and not _ACADEMIC_HEADING_RE.match(text)
        and len(text.split()) >= 2
        and len(text) >= 10
    ]
    if candidates:
        max_size = max(size for _, size, _ in candidates)
        title_lines = [
            text
            for text, size, _ in candidates
            if size >= max_size - 0.5 and len(text.split()) <= 25
        ]
        # Only take contiguous top title lines (at most 3 wrapped lines of the title)
        if title_lines:
            joined = " ".join(title_lines[:3]).strip()
            if 3 <= len(joined.split()) <= 30:
                return joined

    cleaned_meta = re.sub(r"\s+", " ", metadata_title).strip()
    if cleaned_meta and cleaned_meta.lower() not in {"untitled", "document", "microsoft word"}:
        return cleaned_meta

    return filename.rsplit(".", 1)[0].replace("_", " ").strip() or "Uploaded Research Paper"


def extract_text_from_pdf(file_bytes: bytes, filename: str = "document.pdf") -> ExtractedPDF:
    """Extract clean, layout-aware text and academic sections from a PDF byte stream.

    Args:
        file_bytes: Raw bytes of the uploaded PDF file.
        filename: Original filename for display and validation messages.

    Returns:
        ExtractedPDF containing page-wise text, detected sections, clean body text,
        and document statistics.

    Raises:
        PDFExtractionError: If the file is empty, invalid, encrypted, or image-only.
    """
    if not file_bytes:
        raise PDFExtractionError(f"The uploaded file '{filename}' is empty.")

    if not filename.lower().endswith(".pdf") and not file_bytes.lstrip().startswith(b"%PDF"):
        raise PDFExtractionError(
            f"Unsupported file format for '{filename}'. Please upload a valid PDF document."
        )

    try:
        with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
            if doc.needs_pass:
                raise PDFExtractionError(
                    f"'{filename}' is password-protected. Please upload an unlocked PDF."
                )
            if doc.page_count == 0:
                raise PDFExtractionError(f"'{filename}' contains zero pages.")

            page_count = doc.page_count
            raw_meta = doc.metadata or {}
            metadata = {
                "title": str(raw_meta.get("title") or "").strip(),
                "author": str(raw_meta.get("author") or "").strip(),
                "subject": str(raw_meta.get("subject") or "").strip(),
            }

            raw_pages_text: list[str] = []
            ordered_page_lines: list[list[tuple[str, float, bool, tuple[float, float, float, float]]]] = []
            page_heights: list[float] = []
            all_font_sizes: list[float] = []

            for page in doc:
                raw_pages_text.append(_replace_ligatures(page.get_text("text")).strip())
                page_dict = page.get_text("dict")
                page_width = float(page.rect.width)
                page_height = float(page.rect.height)
                page_heights.append(page_height)

                blocks = _order_page_blocks(page_dict.get("blocks", []), page_width)
                page_lines: list[tuple[str, float, bool, tuple[float, float, float, float]]] = []
                for block in blocks:
                    block_lines = _extract_block_lines(block)
                    page_lines.extend(block_lines)
                    for text, size, _, _ in block_lines:
                        if size > 0 and len(text.split()) >= 4:
                            all_font_sizes.append(size)
                ordered_page_lines.append(page_lines)
    except PDFExtractionError:
        raise
    except Exception as exc:
        raise PDFExtractionError(
            f"Could not read '{filename}' as a valid PDF document. ({exc})"
        ) from exc

    if not any(ordered_page_lines) and not any(raw_pages_text):
        raise PDFExtractionError(
            f"No extractable text was found in '{filename}'. The PDF may be empty or a "
            "scanned image-only document (OCR is not supported in Phase I)."
        )

    median_font_size = statistics.median(all_font_sizes) if all_font_sizes else 0.0

    # Detect repeated top/bottom headers & footers across pages.
    boilerplate_keys: set[str] = set()
    if page_count >= 2:
        edge_counter: Counter[str] = Counter()
        for p_idx, lines in enumerate(ordered_page_lines):
            h = page_heights[p_idx] or 800.0
            seen_on_page: set[str] = set()
            for text, _, _, bbox in lines:
                y0, y1 = bbox[1], bbox[3]
                if (y0 < h * 0.09 or y1 > h * 0.91) and len(text.split()) <= 14:
                    key = _normalize_boilerplate_key(text)
                    if key and key not in seen_on_page:
                        seen_on_page.add(key)
                        edge_counter[key] += 1
        threshold = 2 if page_count <= 3 else max(2, page_count // 2)
        boilerplate_keys = {k for k, count in edge_counter.items() if count >= threshold}

    detected_title = _detect_title(
        ordered_page_lines[0] if ordered_page_lines else [],
        metadata.get("title", ""),
        filename,
    )

    pages: list[PageContent] = []
    sections_acc: list[dict] = []
    current_section: dict = {
        "heading": "Document Header / Overview",
        "canonical_type": "Body",
        "page_start": 1,
        "paragraphs": [],
        "is_noise": False,
    }

    for p_idx, lines in enumerate(ordered_page_lines):
        page_num = p_idx + 1
        h = page_heights[p_idx] or 800.0
        page_paragraphs: list[str] = []
        para_buffer = ""

        def _flush_para() -> None:
            nonlocal para_buffer
            cleaned_para = re.sub(r"\s+", " ", para_buffer).strip()
            if cleaned_para:
                page_paragraphs.append(cleaned_para)
                current_section["paragraphs"].append(cleaned_para)
            para_buffer = ""

        for text, max_size, is_bold, bbox in lines:
            if _PAGE_NUMBER_RE.match(text):
                continue
            if boilerplate_keys and (bbox[1] < h * 0.09 or bbox[3] > h * 0.91):
                if _normalize_boilerplate_key(text) in boilerplate_keys:
                    continue

            # Skip duplicating the detected title line on page 1 inside body prose if it stands alone.
            if _is_heading_line(text, max_size, is_bold, median_font_size):
                _flush_para()
                page_paragraphs.append(text)
                if current_section["paragraphs"]:
                    sections_acc.append(current_section)
                is_noise = bool(_NOISE_HEADING_RE.match(text))
                current_section = {
                    "heading": text,
                    "canonical_type": _canonical_section_type(text),
                    "page_start": page_num,
                    "paragraphs": [],
                    "is_noise": is_noise,
                }
            else:
                para_buffer = _append_wrapped_line(para_buffer, text)

        _flush_para()
        clean_page = "\n\n".join(page_paragraphs).strip()
        pages.append(
            PageContent(
                page_number=page_num,
                raw_text=raw_pages_text[p_idx],
                clean_text=clean_page,
                word_count=len(clean_page.split()) if clean_page else 0,
                char_count=len(clean_page),
            )
        )

    if current_section["paragraphs"]:
        sections_acc.append(current_section)

    sections = [
        DocumentSection(
            heading=sec["heading"],
            canonical_type=sec["canonical_type"],
            page_start=sec["page_start"],
            text="\n\n".join(sec["paragraphs"]).strip(),
            word_count=len(" ".join(sec["paragraphs"]).split()),
            is_reference_or_noise=bool(sec["is_noise"]),
        )
        for sec in sections_acc
        if sec["paragraphs"]
        and not (
            sec["heading"] == "Document Header / Overview"
            and re.sub(r"\s+", " ", " ".join(sec["paragraphs"])).strip().lower()
            == detected_title.strip().lower()
        )
    ]

    non_empty_pages = [p.clean_text for p in pages if p.clean_text]
    if not non_empty_pages:
        raise PDFExtractionError(
            f"No readable prose text was found in '{filename}' after removing page headers/numbers."
        )

    full_text = "\n\n".join(non_empty_pages)
    raw_full_text = "\n\n".join(t for t in raw_pages_text if t)

    body_sections = [s for s in sections if not s.is_reference_or_noise]
    excluded_noise = [s.heading for s in sections if s.is_reference_or_noise]
    if body_sections:
        analysis_text = "\n\n".join(f"{s.heading}\n{s.text}" for s in body_sections).strip()
    else:
        analysis_text = full_text

    word_count = len(full_text.split())
    char_count = len(full_text)
    reading_time_minutes = max(1, round(word_count / 200))

    return ExtractedPDF(
        filename=filename,
        detected_title=detected_title,
        page_count=page_count,
        pages=pages,
        sections=sections,
        full_text=full_text,
        analysis_text=analysis_text,
        raw_full_text=raw_full_text,
        word_count=word_count,
        char_count=char_count,
        reading_time_minutes=reading_time_minutes,
        excluded_noise_sections=excluded_noise,
        metadata=metadata,
    )
