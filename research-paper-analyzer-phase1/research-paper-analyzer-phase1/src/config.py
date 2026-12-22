"""Application configuration, Phase I metadata, and NLP constants."""

from __future__ import annotations

APP_TITLE = "Research Paper Analyzer"
APP_SUBTITLE = (
    "Phase I Offline Academic Prototype — PyMuPDF Text Extraction, "
    "TextRank Extractive Summarization, and TF-IDF Question Search"
)
PHASE_LABEL = "Semester 3 · Phase I Prototype"

SYNOPSIS_TITLE = "Research Paper Analyzer and Text Similarity Detection System"

STUDENT_DETAILS = {
    "Candidate Name": "Avvamath Fouzana",
    "Register Number": "25MCA112",
    "Program": "MCA (Artificial Intelligence and Machine Learning), 3rd Semester",
    "Project Supervisor": "Parameshwar R Hegde, PhD (Assistant Professor)",
    "Department": "Department of Computer Science",
    "Institution": "Yenepoya Institute of Arts, Science, Commerce and Management",
    "University": "Yenepoya (Deemed to be University)",
    "Submission Term": "December 2026 (Phase I)",
}

PHASE_1_MODULES = [
    {
        "module": "Module 1",
        "title": "PDF Upload, Validation & Text Extraction",
        "status": "Implemented in Phase I",
        "summary": (
            "Accepts academic PDF documents, validates format and readability, "
            "extracts layout-aware page text using PyMuPDF, detects document "
            "structure, computes statistics, and exports clean TXT files."
        ),
    },
    {
        "module": "Module 2",
        "title": "Text Preprocessing, Summarization & Question Search",
        "status": "Implemented in Phase I",
        "summary": (
            "Performs regex cleaning, stopword filtering, academic sentence "
            "tokenization, TextRank extractive summarization (Short/Medium/Long), "
            "and TF-IDF cosine-similarity question search."
        ),
    },
]

PHASE_2_OUTLOOK = [
    {
        "module": "Module 3",
        "title": "Document Similarity & Matched-Content Analysis",
        "status": "Planned for Semester 4 (Phase II)",
    },
    {
        "module": "Module 4",
        "title": "Full Integration & PDF Analysis Report Generation",
        "status": "Planned for Semester 4 (Phase II)",
    },
    {
        "module": "Module 5",
        "title": "System Testing, Evaluation & Final Deployment",
        "status": "Planned for Semester 4 (Phase II)",
    },
]

NO_RELEVANT_ANSWER_MESSAGE = (
    "No relevant information was found in the uploaded research paper for your query."
)

SUGGESTED_QUESTIONS = [
    "What is the main objective of this paper?",
    "What methodology is used?",
    "What are the main findings and results?",
    "Which algorithms or models achieved the best performance?",
    "What is the conclusion and future work?",
]

OUT_OF_SCOPE_NOTES = [
    "Operates 100% offline with no external APIs or generative AI models.",
    "Does not search external academic databases or the internet.",
    "Requires text-based PDFs; OCR for scanned image-only PDFs is out of scope.",
    "Phase II features (two-paper similarity comparison & PDF reports) are excluded from Phase I.",
]
