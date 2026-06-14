"""
pipeline.py — Canonical Egyptian Legal Corpus Pipeline.

Phases 2-8:
  Phase 2: Canonical Schema Transformation
  Phase 3: Normalization & Deduplication
  Phase 4: Semantic Legal Chunking
  Phase 5: Fr3on Integration
  Phase 6: Parallel Processing
  Phase 7: Checkpoint System
  Phase 8: Output Dataset Generation
"""

import config
import hashlib
import json
import logging
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Helpers ──────────────────────────────────────────────────────────────────


def deterministic_id(*parts: str) -> str:
    """Generate a deterministic MD5 hash ID from string parts."""
    raw = "|".join(str(p) for p in parts)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def normalize_whitespace(text: str) -> str:
    """Normalize whitespace: collapse multiple spaces/newlines, strip edges.

    Does NOT modify Arabic text content.
    """
    if not isinstance(text, str):
        return ""
    # Replace problematic whitespace chars with regular space
    for char in config.WHITESPACE_CHARS:
        text = text.replace(char, " ")
    # Collapse multiple spaces
    text = re.sub(r" +", " ", text)
    # Collapse multiple newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_valid_arabic_text(text: str, min_ratio: float = 0.7) -> bool:
    """Check if text has sufficient Arabic character ratio."""
    if not isinstance(text, str) or len(text.strip()) == 0:
        return False

    arabic_chars = 0
    total_chars = 0
    for ch in text:
        if ch.isprintable():
            total_chars += 1
        cp = ord(ch)
        for start, end in config.ARABIC_UNICODE_RANGES:
            if start <= cp <= end:
                arabic_chars += 1
                break

    if total_chars == 0:
        return False
    return (arabic_chars / total_chars) >= min_ratio


# ── Phase 2: Canonical Schema Transformation ─────────────────────────────────


def transform_fr3on_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Transform a single fr3on row into canonical schema format."""
    canonical = {
        "document_id": "",
        "chunk_id": "",
        "law_name": "",
        "law_category": "",
        "book": "",
        "chapter_title": "",
        "section_title": "",
        "article_number": "",
        "article_title": "",
        "text": "",
        "chunk_type": "qa_pair",
        "parent_chunk_id": None,
        "cross_references": [],
        "source_dataset": "fr3on",
        "language": "ar",
        "metadata": {
            "pipeline_version": config.PIPELINE_VERSION,
            "processing_mode": "deterministic",
            "is_llm_generated": True,
            "original_instruction": "",
            "source_context": "",
            "legal_domain": "",
            "hierarchy_path": "",
            "original_id": "",
            "difficulty": "",
            "subcategory": "",
            "system_prompt": "",
            "original_question_type": "",
        },
    }

    # Map fields using FR3ON_SCHEMA_MAP
    for key, func in config.FR3ON_SCHEMA_MAP.items():
        try:
            value = func(row)
        except Exception as e:
            logger.warning("Error mapping fr3on field '%s': %s", key, e)
            value = ""

        # Route to metadata sub-dict for metadata fields
        if key in ("legal_domain", "hierarchy_path", "original_instruction",
                   "source_context", "original_id", "difficulty", "subcategory", "system_prompt"):
            canonical["metadata"][key] = value
        elif key == "law_category":
            # law_category maps to a canonical top-level field
            canonical["law_category"] = value
            # Also store in metadata for provenance
            canonical["metadata"]["legal_domain"] = value
        elif key in ("is_llm_generated",):
            canonical["metadata"][key] = value
        elif key == "chunk_type":
            canonical["chunk_type"] = value
        elif key == "text":
            canonical["text"] = normalize_whitespace(value)
        else:
            canonical[key] = value

    # Extract question_type from metadata dict
    meta = row.get("metadata", {})
    if isinstance(meta, dict):
        canonical["metadata"]["original_question_type"] = meta.get(
            "question_type", "")

    # Generate deterministic IDs
    # Include original_id to make document_id unique per row
    orig_id = canonical["metadata"].get("original_id", "")
    text_hash = deterministic_id(canonical.get("text", ""))
    doc_id_input = f"{canonical['law_name']}|{canonical['article_number']}|fr3on|{text_hash}|{orig_id}"
    canonical["document_id"] = deterministic_id(doc_id_input)

    chunk_id_input = f"qa|{canonical['law_name']}|{canonical['article_number']}|{orig_id}|{text_hash}"
    canonical["chunk_id"] = deterministic_id(chunk_id_input)

    # Article number from metadata
    if not canonical["article_number"] and isinstance(meta, dict):
        canonical["article_number"] = str(meta.get("article_number", ""))

    # law_name fallback from input field
    if not canonical["law_name"]:
        inp = row.get("input", "")
        if " - " in inp:
            canonical["law_name"] = inp.split(" - ")[0].strip()

    return canonical


def transform_dataflare_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Transform a single dataflare row into canonical schema format."""
    canonical = {
        "document_id": "",
        "chunk_id": "",
        "law_name": "",
        "law_category": "",
        "book": "",
        "chapter_title": "",
        "section_title": "",
        "article_number": "",
        "article_title": "",
        "text": "",
        "chunk_type": "document",
        "parent_chunk_id": None,
        "cross_references": [],
        "source_dataset": "dataflare",
        "language": "ar",
        "metadata": {
            "pipeline_version": config.PIPELINE_VERSION,
            "processing_mode": "deterministic",
            "is_llm_generated": False,
            "original_instruction": "",
            "source_context": "",
            "legal_domain": "",
            "hierarchy_path": "",
            "original_id": "",
            "difficulty": "",
            "subcategory": "",
            "system_prompt": "",
            "categories_list": [],
            "tokens": 0,
        },
    }

    for key, func in config.DATAFLAIRE_SCHEMA_MAP.items():
        try:
            value = func(row)
        except Exception as e:
            logger.warning("Error mapping dataflare field '%s': %s", key, e)
            value = ""

        if key in ("categories_list", "tokens"):
            canonical["metadata"][key] = value
        elif key in ("is_llm_generated",):
            canonical["metadata"][key] = value
        elif key == "chunk_type":
            canonical["chunk_type"] = value
        elif key == "text":
            canonical["text"] = normalize_whitespace(value)
        elif key == "law_category":
            canonical["law_category"] = value
        else:
            canonical[key] = value

    # Generate deterministic document_id (include text hash for uniqueness)
    text_hash = deterministic_id(canonical.get("text", ""))
    doc_id_input = f"{canonical['law_name']}|dataflare|{canonical['metadata']['tokens']}|{text_hash}"
    canonical["document_id"] = deterministic_id(doc_id_input)
    canonical["chunk_id"] = canonical["document_id"]

    return canonical


# ── Phase 3: Normalization ───────────────────────────────────────────────────


def normalize_dataset(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Apply normalization rules to a list of canonical records.

    Steps:
    1. Remove empty text
    2. Remove records with insufficient Arabic text
    3. Deduplicate by text hash
    """
    logger.info("Normalizing %d records...", len(records))

    seen_text_hashes = set()
    normalized = []

    for rec in records:
        text = rec.get("text", "")
        if not text or not text.strip():
            continue

        # Check Arabic validity
        if not is_valid_arabic_text(text):
            logger.debug("Skipping record with insufficient Arabic text: %s",
                         rec.get("chunk_id", "")[:16])
            continue

        # Deduplicate by text content hash
        text_hash = deterministic_id(text)
        if text_hash in seen_text_hashes:
            continue
        seen_text_hashes.add(text_hash)

        normalized.append(rec)

    dropped = len(records) - len(normalized)
    if dropped > 0:
        logger.info(
            "Normalization dropped %d records (empty/invalid/duplicate)", dropped)

    return normalized


# ── Phase 4: Semantic Legal Chunking ─────────────────────────────────────────


def chunk_legal_text(
    text: str,
    parent_doc_id: str,
    parent_law_name: str,
    parent_law_category: str,
) -> List[Dict[str, Any]]:
    """Split a legal text into semantic chunks using article markers.

    Returns a list of chunk dicts with metadata inheritance.
    """
    if not text or not isinstance(text, str):
        return []

    # Try each pattern until one produces a split
    best_chunks = None
    best_pattern_idx = None

    for idx, pattern in enumerate(config.CHUNK_PATTERNS):
        parts = re.split(pattern, text)
        parts = [p.strip() for p in parts if p.strip()]
        if len(parts) > 1:
            best_chunks = parts
            best_pattern_idx = idx
            break

    # If no pattern splits the text, return as single chunk
    if best_chunks is None:
        return []

    chunks = []
    for i, chunk_text in enumerate(best_chunks):
        # Detect chunk type and article number
        chunk_type = "article"
        article_num = ""

        article_match = re.search(
            r"(المادة|مادة)\s*(\d+)",
            chunk_text[:100]  # Check first 100 chars
        )
        if article_match:
            article_num = article_match.group(2)

        # Check for clause markers
        if re.match(r"^[أ-ي]\s*[-–—]", chunk_text[:5]):
            chunk_type = "clause"

        chunk_id = deterministic_id(
            parent_doc_id, str(i), chunk_text[:50]
        )

        chunk = {
            "document_id": parent_doc_id,
            "chunk_id": chunk_id,
            "law_name": parent_law_name,
            "law_category": parent_law_category,
            "book": "",
            "chapter_title": "",
            "section_title": "",
            "article_number": article_num,
            "article_title": "",
            "text": normalize_whitespace(chunk_text),
            "chunk_type": chunk_type,
            "parent_chunk_id": parent_doc_id,
            "cross_references": [],
            "source_dataset": "dataflare",
            "language": "ar",
            "metadata": {
                "pipeline_version": config.PIPELINE_VERSION,
                "processing_mode": "deterministic",
                "is_llm_generated": False,
                "original_instruction": "",
                "source_context": "",
                "legal_domain": "",
                "hierarchy_path": "",
                "original_id": "",
                "difficulty": "",
                "subcategory": "",
                "system_prompt": "",
                "chunk_index": i,
                "total_chunks": len(best_chunks),
                "split_pattern_idx": best_pattern_idx,
            },
        }
        chunks.append(chunk)

    return chunks


def chunk_dataflare_records(
    records: List[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Apply semantic chunking to dataflare records.

    Returns (all_records_including_parents, chunked_articles_only).
    all_records = original parent documents + their article chunks.
    chunked   = only the article chunks (for RAG-optimized output).
    """
    all_records = []
    chunked_only = []

    for rec in records:
        chunks = chunk_legal_text(
            text=rec.get("text", ""),
            parent_doc_id=rec.get("document_id", ""),
            parent_law_name=rec.get("law_name", ""),
            parent_law_category=rec.get("law_category", ""),
        )
        if chunks:
            # Include parent document as chunk_type='document' for hierarchy integrity
            parent = dict(rec)
            parent["chunk_type"] = "document"
            parent["parent_chunk_id"] = None
            all_records.append(parent)
            all_records.extend(chunks)
            chunked_only.extend(chunks)
        else:
            # No splitting possible — keep as single document chunk
            rec["chunk_type"] = "document"
            rec["parent_chunk_id"] = None
            all_records.append(rec)

    logger.info("Chunking complete: %d total (parents + children), %d article chunks",
                len(all_records), len(chunked_only))

    return all_records, chunked_only


# ── Phase 5: Fr3on Integration ───────────────────────────────────────────────


def process_fr3on_records(
    records: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Process fr3on records: preserve QA structure, extract references.

    fr3on records are NOT chunked. Each QA pair remains as-is.
    References between fr3on and dataflare articles can be established
    via shared law_name + article_number.
    """
    logger.info(
        "Processing %d fr3on records (preserving QA structure)...", len(records))

    for rec in records:
        # Ensure chunk_type is qa_pair
        rec["chunk_type"] = "qa_pair"

        # Cross-references are empty for now (future phase can populate)
        rec["cross_references"] = []

    return records


# ── Phase 6+7: Parallel Processing + Checkpoint System ───────────────────────


class CheckpointManager:
    """Thread-safe checkpoint manager for resumable pipeline execution."""

    def __init__(self, checkpoint_path: str):
        self.checkpoint_path = checkpoint_path
        self.lock = threading.Lock()
        self.state = self._load()

    def _load(self) -> Dict:
        """Load checkpoint state from disk."""
        if os.path.exists(self.checkpoint_path):
            try:
                with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                    state = json.load(f)
                logger.info("Loaded checkpoint: %s", self.checkpoint_path)
                return state
            except (json.JSONDecodeError, IOError) as e:
                logger.warning(
                    "Could not load checkpoint: %s. Starting fresh.", e)
        return {
            "pipeline_version": config.PIPELINE_VERSION,
            "last_batch_index": -1,
            "processed_document_ids": [],
            "processed_chunk_ids": [],
            "total_records_processed": 0,
        }

    def save(self, batch_index: int, document_ids: List[str],
             chunk_ids: List[str]):
        """Save checkpoint state atomically."""
        with self.lock:
            self.state["last_batch_index"] = batch_index
            self.state["processed_document_ids"].extend(document_ids)
            self.state["processed_chunk_ids"].extend(chunk_ids)
            self.state["total_records_processed"] = len(
                self.state["processed_document_ids"]
            )
            self.state["total_chunks_processed"] = len(
                self.state["processed_chunk_ids"]
            )
            # Write atomically (write to temp, then rename)
            tmp_path = self.checkpoint_path + ".tmp"
            try:
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(self.state, f, ensure_ascii=False, indent=2)
                os.replace(tmp_path, self.checkpoint_path)
            except Exception as e:
                logger.error("Failed to save checkpoint: %s", e)

    def is_processed(self, doc_id: str) -> bool:
        """Check if a document ID has already been processed."""
        return doc_id in self.state["processed_document_ids"]

    @property
    def last_batch_index(self) -> int:
        return self.state.get("last_batch_index", -1)

    @property
    def total_processed(self) -> int:
        return self.state.get("total_records_processed", 0)


def process_batch(
    batch: List[Dict[str, Any]],
    source: str,
    checkpoint_mgr: Optional[CheckpointManager] = None,
) -> List[Dict[str, Any]]:
    """Process a single batch of raw rows into canonical records.

    Args:
        batch: List of raw row dicts.
        source: "fr3on" or "dataflare".
        checkpoint_mgr: Optional checkpoint manager for skip logic.

    Returns:
        List of canonical record dicts.
    """
    results = []
    for raw_row in batch:
        if source == "fr3on":
            rec = transform_fr3on_row(raw_row)
        else:
            rec = transform_dataflare_row(raw_row)

        # Skip if already processed (checkpoint recovery)
        if checkpoint_mgr and checkpoint_mgr.is_processed(rec.get("document_id", "")):
            continue

        results.append(rec)

    return results


def run_pipeline(
    df_fr3on: pd.DataFrame,
    df_dataflare: pd.DataFrame,
    checkpoint_mgr: Optional[CheckpointManager] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run the full pipeline: transform, normalize, chunk, integrate.

    Returns (all_unified_records, all_chunked_records).
    """
    all_unified = []
    all_chunks = []

    # ── Process DataFlare (with chunking) ──
    logger.info("Processing DataFlare dataset (%d rows)...", len(df_dataflare))
    dataflare_raw = df_dataflare.to_dict(orient="records")

    # Phase 2: Transform
    dataflare_canonical = []
    with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as executor:
        future_to_batch = {}
        for i in range(0, len(dataflare_raw), config.BATCH_SIZE):
            batch = dataflare_raw[i:i + config.BATCH_SIZE]
            future = executor.submit(
                process_batch, batch, "dataflare", checkpoint_mgr
            )
            future_to_batch[future] = i

        for future in as_completed(future_to_batch):
            try:
                dataflare_canonical.extend(future.result())
            except Exception as e:
                logger.error("Batch processing failed: %s", e)

    logger.info("DataFlare canonical records: %d", len(dataflare_canonical))

    # Phase 3: Normalize
    dataflare_normalized = normalize_dataset(dataflare_canonical)
    logger.info("DataFlare after normalization: %d", len(dataflare_normalized))

    # Phase 4: Chunk
    dataflare_all, dataflare_chunks = chunk_dataflare_records(
        dataflare_normalized)
    logger.info("DataFlare after chunking: %d total (parents+children), %d article chunks",
                len(dataflare_all), len(dataflare_chunks))
    all_chunks.extend(dataflare_chunks)

    # ── Process FR3ON (no chunking) ──
    logger.info("Processing FR3ON dataset (%d rows)...", len(df_fr3on))
    fr3on_raw = df_fr3on.to_dict(orient="records")

    fr3on_canonical = []
    with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as executor:
        future_to_batch = {}
        for i in range(0, len(fr3on_raw), config.BATCH_SIZE):
            batch = fr3on_raw[i:i + config.BATCH_SIZE]
            future = executor.submit(
                process_batch, batch, "fr3on", checkpoint_mgr
            )
            future_to_batch[future] = i

        for future in as_completed(future_to_batch):
            try:
                fr3on_canonical.extend(future.result())
            except Exception as e:
                logger.error("Batch processing failed: %s", e)

    logger.info("FR3ON canonical records: %d", len(fr3on_canonical))

    # Phase 3: Normalize
    fr3on_normalized = normalize_dataset(fr3on_canonical)
    logger.info("FR3ON after normalization: %d", len(fr3on_normalized))

    # Phase 5: Integrate (preserve QA structure)
    fr3on_final = process_fr3on_records(fr3on_normalized)

    # Combine all records
    all_unified.extend(dataflare_all)
    all_unified.extend(fr3on_final)

    logger.info("Total unified records: %d", len(all_unified))

    return all_unified, all_chunks


# ── Phase 8: Output Dataset Generation ───────────────────────────────────────


def records_to_dataframe(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert list of canonical records to a pandas DataFrame.

    Handles nested metadata by serializing to JSON string.
    """
    if not records:
        return pd.DataFrame()

    # Flatten: keep top-level fields, serialize metadata dict to JSON string
    flat_records = []
    for rec in records:
        flat = {}
        for key, value in rec.items():
            if key == "metadata" and isinstance(value, dict):
                flat[key] = json.dumps(value, ensure_ascii=False)
            elif isinstance(value, (list, dict)):
                flat[key] = json.dumps(
                    value, ensure_ascii=False) if value else ""
            elif value is None:
                flat[key] = ""
            else:
                flat[key] = value
        flat_records.append(flat)

    df = pd.DataFrame(flat_records)

    # Ensure consistent column order
    expected_cols = [
        "document_id", "chunk_id", "law_name", "law_category",
        "book", "chapter_title", "section_title", "article_number",
        "article_title", "text", "chunk_type", "parent_chunk_id",
        "cross_references", "source_dataset", "language", "metadata",
    ]
    for col in expected_cols:
        if col not in df.columns:
            df[col] = ""
    df = df[[c for c in expected_cols if c in df.columns]]

    return df


def generate_training_source(
    unified_df: pd.DataFrame,
) -> pd.DataFrame:
    """Generate a lightweight training dataset for future fine-tuning.

    Excludes bulky/irrelevant fields.
    """
    exclude = config.TRAINING_EXCLUDED_FIELDS
    keep_cols = [c for c in unified_df.columns if c not in exclude]
    return unified_df[keep_cols].copy()


def save_outputs(
    unified_records: List[Dict[str, Any]],
    chunked_records: List[Dict[str, Any]],
):
    """Save all three output parquet datasets."""
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # 1. Canonical Legal Corpus
    logger.info("Generating canonical_legal_corpus.parquet...")
    df_corpus = records_to_dataframe(unified_records)
    corpus_path = os.path.join(
        config.OUTPUT_DIR, "canonical_legal_corpus.parquet")
    df_corpus.to_parquet(corpus_path, index=False, engine="pyarrow")
    logger.info("Saved: %s (%d rows)", corpus_path, len(df_corpus))

    # 2. Legal Chunks (RAG-optimized)
    logger.info("Generating legal_chunks.parquet...")
    df_chunks = records_to_dataframe(chunked_records)
    chunks_path = os.path.join(config.OUTPUT_DIR, "legal_chunks.parquet")
    df_chunks.to_parquet(chunks_path, index=False, engine="pyarrow")
    logger.info("Saved: %s (%d rows)", chunks_path, len(df_chunks))

    # 3. Training Source (lightweight)
    logger.info("Generating training_source.parquet...")
    df_train = generate_training_source(df_corpus)
    train_path = os.path.join(config.OUTPUT_DIR, "training_source.parquet")
    df_train.to_parquet(train_path, index=False, engine="pyarrow")
    logger.info("Saved: %s (%d rows)", train_path, len(df_train))

    return {
        "canonical_legal_corpus": {"path": corpus_path, "rows": len(df_corpus)},
        "legal_chunks": {"path": chunks_path, "rows": len(df_chunks)},
        "training_source": {"path": train_path, "rows": len(df_train)},
    }


# ── Main Pipeline Entry Point ────────────────────────────────────────────────


def main(use_checkpoint: bool = True):
    """Run the full corpus pipeline from load to output."""
    logger.info("=" * 60)
    logger.info("EGYPTIAN LEGAL CORPUS PIPELINE v%s", config.PIPELINE_VERSION)
    logger.info("=" * 60)

    # Create output directories
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    # Checkpoint setup
    checkpoint_mgr = None
    if use_checkpoint:
        checkpoint_path = os.path.join(
            config.CHECKPOINT_DIR, "progress.json"
        )
        checkpoint_mgr = CheckpointManager(checkpoint_path)
        logger.info("Checkpoint: %s (resuming from batch %d, %d docs processed)",
                    checkpoint_path,
                    checkpoint_mgr.last_batch_index,
                    checkpoint_mgr.total_processed)

    # Load datasets
    logger.info("Loading datasets...")
    df_fr3on = pd.read_parquet(config.FR3ON_PATH)
    df_dataflare = pd.read_parquet(config.DATAFLAIRE_PATH)
    logger.info("Loaded fr3on: %d rows", len(df_fr3on))
    logger.info("Loaded dataflare: %d rows", len(df_dataflare))

    # Run pipeline
    unified_records, chunked_records = run_pipeline(
        df_fr3on, df_dataflare, checkpoint_mgr
    )

    # Save outputs
    output_info = save_outputs(unified_records, chunked_records)

    # Print summary
    print()
    print("=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    for name, info in output_info.items():
        print(f"  {name}: {info['rows']:>6} rows -> {info['path']}")
    print(f"  Total unified records: {len(unified_records)}")
    print(f"  Total chunks: {len(chunked_records)}")

    return unified_records, chunked_records, output_info


if __name__ == "__main__":
    main()
