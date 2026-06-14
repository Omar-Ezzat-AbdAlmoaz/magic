"""
config.py — Central configuration for the Egyptian Legal Corpus Pipeline.

All paths, schema definitions, column mappings, chunking patterns,
validation thresholds, and pipeline parameters are defined here.
"""

import os

# ── Paths ────────────────────────────────────────────────────────────────────

WORKSPACE_ROOT = r"c:\Users\IRON LAPTOP\Desktop\Graduation Project"

INPUT_DIR = WORKSPACE_ROOT
OUTPUT_DIR = os.path.join(WORKSPACE_ROOT, "data", "processed")
ANALYSIS_DIR = os.path.join(WORKSPACE_ROOT, "data", "analysis")
CHECKPOINT_DIR = os.path.join(WORKSPACE_ROOT, "data", "checkpoints")
REPORTS_DIR = os.path.join(WORKSPACE_ROOT, "data", "reports")

FR3ON_PATH = os.path.join(INPUT_DIR, "fr3on.parquet")
DATAFLAIRE_PATH = os.path.join(INPUT_DIR, "dataflare.parquet")

# ── Pipeline Parameters ──────────────────────────────────────────────────────

BATCH_SIZE = 100
MAX_WORKERS = 4
CHECKPOINT_INTERVAL = 10
PIPELINE_VERSION = "v2.0"

# ── Canonical Schema Definition ──────────────────────────────────────────────

CANONICAL_SCHEMA = {
    "document_id": "string (deterministic MD5 hash)",
    "chunk_id": "string (deterministic MD5 hash)",
    "law_name": "string",
    "law_category": "string",
    "book": "string or empty",
    "chapter_title": "string or empty",
    "section_title": "string or empty",
    "article_number": "string",
    "article_title": "string or empty",
    "text": "EXACT ORIGINAL TEXT — see provenance tracking in metadata",
    "chunk_type": "article | clause | section | qa_pair | document",
    "parent_chunk_id": "string or null",
    "cross_references": [],
    "source_dataset": "fr3on | dataflare",
    "language": "ar",
    "metadata": {
        "pipeline_version": PIPELINE_VERSION,
        "processing_mode": "deterministic",
        "is_llm_generated": False,
        "original_instruction": "",
        "source_context": "",
        "legal_domain": "",
        "hierarchy_path": "",
        "original_id": "",
    },
}

# Fields excluded from training_source.parquet (lightweight dataset)
TRAINING_EXCLUDED_FIELDS = {
    "cross_references", "book", "chapter_title",
    "section_title", "article_title",
}

# Fields with list/dict types that are unhashable — used for safe duplicate detection
UNHASHABLE_FIELDS = {"cross_references", "metadata"}

# ── FR3ON → Canonical Column Mapping ─────────────────────────────────────────

FR3ON_SCHEMA_MAP = {
    # Direct column copies
    "text": lambda row: row.get("output", ""),
    "source_dataset": lambda _: "fr3on",
    "language": lambda _: "ar",
    # Metadata extraction from fr3on.metadata dict
    "law_name": lambda row: (
        row.get("metadata", {}).get("document_title", "")
        if isinstance(row.get("metadata"), dict)
        else ""
    ),
    "article_number": lambda row: (
        row.get("metadata", {}).get("article_number", "")
        if isinstance(row.get("metadata"), dict)
        else ""
    ),
    "law_category": lambda row: (
        row.get("metadata", {}).get("legal_domain", "")
        if isinstance(row.get("metadata"), dict)
        else ""
    ),
    "legal_domain": lambda row: (
        row.get("metadata", {}).get("legal_domain", "")
        if isinstance(row.get("metadata"), dict)
        else ""
    ),
    "hierarchy_path": lambda row: (
        row.get("metadata", {}).get("hierarchy", "")
        if isinstance(row.get("metadata"), dict)
        else ""
    ),
    # QA-specific metadata
    "original_instruction": lambda row: row.get("instruction", ""),
    "source_context": lambda row: row.get("input", ""),
    "original_id": lambda row: row.get("id", ""),
    # All fr3on records are LLM-generated QA pairs
    "is_llm_generated": lambda _: True,
    "chunk_type": lambda _: "qa_pair",
    "difficulty": lambda row: row.get("difficulty", ""),
    "subcategory": lambda row: row.get("subcategory", ""),
    "system_prompt": lambda row: row.get("system", ""),
}

# ── DataFlare → Canonical Column Mapping ─────────────────────────────────────

DATAFLAIRE_SCHEMA_MAP = {
    "text": lambda row: row.get("text", ""),
    "law_name": lambda row: row.get("law_name", ""),
    "source_dataset": lambda _: "dataflare",
    "language": lambda _: "ar",
    # Extract first category as law_category if available
    "law_category": lambda row: (
        row.get("categories", [""])[0]
        if isinstance(row.get("categories"), (list, tuple)) and len(row["categories"]) > 0
        else str(row.get("categories", ""))
    ),
    # DataFlare records are original legal text
    "is_llm_generated": lambda _: False,
    "chunk_type": lambda _: "document",
    "article_number": lambda _: "",
    "legal_domain": lambda _: "",
    "hierarchy_path": lambda _: "",
    "original_instruction": lambda _: "",
    "source_context": lambda _: "",
    "original_id": lambda _: "",
    "difficulty": lambda _: "",
    "subcategory": lambda _: "",
    "system_prompt": lambda _: "",
    "tokens": lambda row: row.get("tokens", 0),
    # Store full categories list in metadata
    "categories_list": lambda row: (
        list(row.get("categories", []))
        if isinstance(row.get("categories"), (list, tuple))
        else []
    ),
}

# ── Chunking Patterns (Phase 4) ──────────────────────────────────────────────

# Ordered list of regex patterns for semantic legal chunking of Arabic text.
# Applied in order; the first successful split is used.
CHUNK_PATTERNS = [
    # Pattern 1: Standard article marker at start of line
    r"(?=\nالمادة\s)",
    # Pattern 2: Short form "مادة" at start of line
    r"(?=\nمادة\s)",
    # Pattern 3: Numbered article "1-", "2-", etc.
    r"(?=\n\d+\s*[-–—])",
    # Pattern 4: Arabic clause markers "أ-", "ب-", "ج-", etc.
    r"(?=\n[أ-ي]\s*[-–—])",
    # Pattern 5: Article marker without newline
    r"(?=المادة\s+\d+)",
    # Pattern 6: Short form without newline
    r"(?=مادة\s+\d+)",
    # Pattern 7: Section markers
    r"(?=\nالفصل\s|الباب\s|القسم\s)",
]

# ── Validation Thresholds (Phase 9) ──────────────────────────────────────────

THRESHOLDS = {
    "max_missing_fields_ratio": 0.05,      # Fail if >5% required fields missing
    "max_empty_text_ratio": 0.01,          # Fail if >1% text fields empty
    "max_duplicate_ratio": 0.02,           # Fail if >2% duplicate chunks
    # Fail if <70% meaningful chars are Arabic (legal docs contain many numerals/case IDs)
    "min_arabic_text_ratio": 0.70,
}

# Arabic Unicode blocks for validation
# Includes Arabic letters, digits, and common punctuation used in legal texts
ARABIC_UNICODE_RANGES = [
    (0x0600, 0x06FF),   # Arabic (letters, digits, punctuation)
    (0x0750, 0x077F),   # Arabic Supplement
    (0x08A0, 0x08FF),   # Arabic Extended-A
    (0xFB50, 0xFDFF),   # Arabic Presentation Forms-A
    (0xFE70, 0xFEFF),   # Arabic Presentation Forms-B
    (0x0660, 0x0669),   # Arabic-Indic digits (٠-٩)
    (0x060C, 0x060C),   # Arabic comma
    (0x061B, 0x061B),   # Arabic semicolon
    (0x061F, 0x061F),   # Arabic question mark
    (0x0640, 0x0640),   # Tatweel / Kashida
    (0x066A, 0x066D),   # Arabic percent, decimal, asterisk
]

# Whitespace normalization: characters to collapse
WHITESPACE_CHARS = {
    "\u200b",  # zero-width space
    "\u200c",  # zero-width non-joiner
    "\u200d",  # zero-width joiner
    "\u00a0",  # non-breaking space
    "\t",      # tab
    "\r",      # carriage return
}
