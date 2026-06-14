# Egyptian Legal Corpus Pipeline

**Version**: 2.0  
**Last Updated**: 2026-06-09  
**Status**: Production-Ready

---

## Overview

This pipeline transforms raw Egyptian legal datasets into a canonical, structured corpus ready for:

- **RAG (Retrieval-Augmented Generation)**: Semantic article chunks for embedding and retrieval
- **Fine-tuning SILMA-Kashif-2B-Instruct**: Clean, structured training data
- **Future QA Dataset Generation**: Ground truth legal articles for question generation
- **Future Legal Reasoning Datasets**: Structured legal text for reasoning tasks

---

## What Was Built

### Architecture

```
corpus_pipeline/
├── config.py          # Central configuration (paths, schemas, thresholds)
├── analyzer.py        # Phase 1: Data profiling & schema analysis
├── pipeline.py        # Phases 2-8: Transform, normalize, chunk, output
├── validate.py        # Phase 9: Quality assurance & validation
├── main.py           # Orchestrator (single entry point)
└── requirements.txt  # Dependencies
```

### Input Datasets

| Dataset | File | Rows | Columns | Purpose |
|---------|------|------|---------|---------|
| **DataFlare** | `dataflare.parquet` | 2,434 | 4 (law_name, categories, text, tokens) | Raw Egyptian legal corpus |
| **FR3ON** | `fr3on.parquet` | 5,230 | 9 (instruction, input, output, metadata) | Legal QA pairs (LLM-generated) |

### Output Datasets

| Dataset | File | Rows | Size | Use Case |
|---------|------|------|------|----------|
| **Canonical Legal Corpus** | `canonical_legal_corpus.parquet` | 23,068 | 35.0 MB | Master dataset (all data) |
| **Legal Chunks** | `legal_chunks.parquet` | 19,120 | 18.9 MB | RAG-optimized article chunks |
| **Training Source** | `training_source.parquet` | 23,068 | 35.0 MB | Fine-tuning dataset |

---

## Pipeline Phases

### Phase 1: Data Profiling (`analyzer.py`)

**What it does:**
- Loads both parquet files
- Detects schema structure (columns, dtypes, nulls)
- Identifies corrupted records (null bytes, truncation, encoding issues)
- Maps dataset structures between FR3ON and DataFlare
- Generates analysis reports

**Outputs:**
- `data/analysis/schema_report.json` (full analysis)
- `data/analysis/data_profile_summary.json` (summary)

**Key Findings from Your Data:**
- FR3ON: 5,230 rows, no missing values, 3 unique legal domains
- DataFlare: 2,434 rows, 342 duplicates (text+law_name), 20,442 article markers found
- DataFlare text contains ~8.4 articles per document on average

---

### Phase 2: Canonical Schema Transformation (`pipeline.py`)

**What it does:**
- Transforms both datasets into a unified canonical schema
- Extracts metadata from nested structures (FR3ON's `metadata` dict, DataFlare's `categories` list)
- Generates deterministic IDs using MD5 hashes

**Canonical Schema:**
```python
{
    "document_id": "MD5 hash (unique per row)",
    "chunk_id": "MD5 hash (unique per chunk)",
    "law_name": "string",
    "law_category": "string",
    "book": "string or empty",
    "chapter_title": "string or empty",
    "section_title": "string or empty",
    "article_number": "string",
    "article_title": "string or empty",
    "text": "Arabic legal text",
    "chunk_type": "article | document | qa_pair",
    "parent_chunk_id": "string or null",
    "cross_references": [],
    "source_dataset": "fr3on | dataflare",
    "language": "ar",
    "metadata": {
        "pipeline_version": "v2.0",
        "processing_mode": "deterministic",
        "is_llm_generated": true/false,
        "original_instruction": "",
        "source_context": "",
        "legal_domain": "",
        "hierarchy_path": "",
        "original_id": "",
        ...
    }
}
```

**Key Design Decisions:**

1. **FR3ON `output` field marked `is_llm_generated=true`**
   - The `output` column contains LLM-generated answers, not pure legal text
   - Metadata tracks provenance so future systems can filter if needed

2. **Deterministic IDs via MD5 hashing**
   - `document_id = MD5(law_name + article_number + source + text_hash)`
   - `chunk_id = MD5(parent_doc_id + chunk_index + text[:50])`
   - Ensures reproducibility across runs

3. **FR3ON legal text extraction**
   - `instruction` → metadata.original_instruction
   - `input` → metadata.source_context (parses "law_name - article_number")
   - `output` → text field (used as legal text, marked as LLM-generated)

---

### Phase 3: Normalization & Deduplication (`pipeline.py`)

**What it does:**
- Removes empty text fields
- Removes records with insufficient Arabic text (<70% Arabic characters)
- Deduplicates by text hash (exact content matching)
- Normalizes whitespace (collapse multiple spaces/newlines, strip edges)

**Rules:**
- **Preserves Arabic legal text EXACTLY** (no modification)
- Removes duplicates only (not variations)
- Safe whitespace normalization only

**Results:**
- DataFlare: 2,434 → 2,026 records (408 removed: duplicates + invalid)
- FR3ON: 5,230 → 1,922 records (3,308 removed: duplicates + low Arabic ratio)

---

### Phase 4: Semantic Legal Chunking (`pipeline.py`)

**What it does:**
- Splits DataFlare documents into article-level chunks
- Uses regex patterns to detect legal structure markers
- Assigns deterministic `chunk_id` to each chunk
- Maintains `parent_chunk_id` hierarchy

**Chunking Patterns (applied in order):**
```python
1. r"(?=\nالمادة\s)"      # Standard article marker at line start
2. r"(?=\nمادة\s)"        # Short form at line start
3. r"(?=\n\d+\s*[-–—])"   # Numbered article "1-", "2-", etc.
4. r"(?=\n[أ-ي]\s*[-–—])" # Arabic clause markers "أ-", "ب-", "ج-"
5. r"(?=المادة\s+\d+)"    # Article marker without newline
6. r"(?=مادة\s+\d+)"      # Short form without newline
7. r"(?=\nالفصل\s|الباب\s|القسم\s)"  # Section markers
```

**Chunk Types:**
- `document`: Parent document (full text, not split)
- `article`: Individual article chunk (split unit)
- `clause`: Sub-article clause (if detected)

**Results:**
- 2,026 documents → 21,146 total records (2,026 parents + 19,120 article chunks)
- All 19,120 chunks have valid `parent_chunk_id` references
- Average chunk length: 1,443 characters

**Important:**
- FR3ON records are NOT chunked (already at QA pair level)
- Only DataFlare documents are split into articles

---

### Phase 5: FR3ON Integration (`pipeline.py`)

**What it does:**
- Preserves FR3ON QA structure (no merging into corpus)
- Extracts legal references from `input` field
- Maps QA entries to canonical articles via `law_name` + `article_number`
- Marks all FR3ON records with `is_llm_generated=true`

**Key Principle:**
- **DO NOT merge QA pairs into corpus text**
- Keep FR3ON as separate dataset layer
- Cross-references can be established later via shared `law_name` + `article_number`

---

### Phase 6: Parallel Processing (`pipeline.py`)

**What it does:**
- Uses `ThreadPoolExecutor` with configurable `max_workers=4`
- Processes data in batches of `BATCH_SIZE=100`
- Thread-safe checkpoint writing (Lock-protected)

**Performance:**
- Full pipeline: ~26 seconds on local machine
- Memory-efficient: uses pandas batch operations

---

### Phase 7: Checkpoint System (`pipeline.py`)

**What it does:**
- Saves progress to `data/checkpoints/progress.json`
- Tracks: `last_batch_index`, `processed_document_ids`, `processed_chunk_ids`
- On restart: resumes from last checkpoint, skips already-processed rows

**Checkpoint Format:**
```json
{
    "pipeline_version": "v2.0",
    "last_batch_index": 50,
    "processed_document_ids": ["hash1", "hash2", ...],
    "processed_chunk_ids": ["hash1", "hash2", ...],
    "total_records_processed": 5000
}
```

**Usage:**
- Automatically saves every `CHECKPOINT_INTERVAL=10` batches
- Set `use_checkpoint=False` in `main.py` to force fresh run

---

### Phase 8: Output Dataset Generation (`pipeline.py`)

**What it does:**
- Generates three parquet files in `data/processed/`
- Flattens nested metadata to JSON strings for parquet compatibility

**Output Files:**

1. **`canonical_legal_corpus.parquet`** (35.0 MB, 23,068 rows)
   - All 16 columns from canonical schema
   - Includes parent documents + article chunks + FR3ON QA pairs
   - Use: Central source of truth

2. **`legal_chunks.parquet`** (18.9 MB, 19,120 rows)
   - Only article chunks from DataFlare (no parent documents)
   - All chunks have `parent_chunk_id` for hierarchy
   - Use: **Directly ready for RAG** (embed, index, retrieve)

3. **`training_source.parquet`** (35.0 MB, 23,068 rows)
   - Lightweight schema (excludes `cross_references`, `book`, `chapter_title`, `section_title`, `article_title`)
   - 11 columns only
   - Use: **Directly ready for fine-tuning** SILMA-Kashif

---

### Phase 9: Validation (`validate.py`)

**What it does:**
- Runs 6 validation checks on all output datasets
- Generates structured validation report
- Prints console summary with pass/fail status

**Validation Checks:**

| Check | Description | Threshold | Result |
|-------|-------------|-----------|--------|
| **Schema Compliance** | All required fields present | 100% | PASS |
| **Missing Fields** | Ratio of missing cells | <5% | PASS (0.00%) |
| **Empty Text** | Ratio of empty text fields | <1% | PASS (0.00%) |
| **Duplicates** | Unique `chunk_id` values | <2% | PASS (0%) |
| **Arabic Validity** | Arabic character ratio | >70% | PASS (92.3%) |
| **Chunk Integrity** | Parent-child references valid | 100% | PASS |

**Outputs:**
- `data/reports/validation_report.json` (detailed report)

**Arabic Text Validity:**
- 92.3% of records pass 70% Arabic threshold
- Legal texts naturally contain 20-25% non-Arabic characters (numbers, case IDs, dates)
- Threshold set to 70% (not 90%) to accommodate legal document structure

---

## How to Run

### Prerequisites

```bash
# Install dependencies
pip install -r corpus_pipeline/requirements.txt
```

### Single Command Execution

```bash
# Run full pipeline (analyzer → pipeline → validator)
python corpus_pipeline/main.py
```

### Step-by-Step Execution

```bash
# Step 1: Data profiling
python corpus_pipeline/analyzer.py

# Step 2: Corpus pipeline (transform, chunk, output)
python corpus_pipeline/pipeline.py

# Step 3: Validation
python corpus_pipeline/validate.py
```

### Resume from Checkpoint

If pipeline crashes, re-run `main.py` and it will automatically resume from the last checkpoint.

To force fresh run:
```python
# Edit main.py, line 73:
unified, chunks, output_info = pipeline_main(use_checkpoint=False)
```

---

## Do You Still Need the .py Files?

### Yes — Keep the .py Files

**Reasons:**

1. **Reproducibility**: The pipeline is deterministic. If you need to regenerate the corpus (e.g., updated input data, new laws), you re-run the pipeline.

2. **Customization**: You may need to:
   - Add new chunking patterns
   - Adjust validation thresholds
   - Modify the canonical schema
   - Add new data sources

3. **Debugging**: If validation fails or you need to investigate data quality issues, the pipeline code is essential.

4. **Future Phases**: The corpus is the foundation for:
   - QA dataset generation (requires `canonical_legal_corpus.parquet` + LLM)
   - Legal reasoning datasets (requires structured corpus)
   - Cross-reference extraction (requires `law_name` + `article_number` mappings)

### The Parquet Files Are Self-Contained

**However**, once generated, the **parquet files are fully usable** without the pipeline:

- `legal_chunks.parquet` → Load directly into your RAG system
- `training_source.parquet` → Load directly into your fine-tuning script
- `canonical_legal_corpus.parquet` → Load for analysis or future processing

**Example usage without pipeline:**

```python
import pandas as pd

# Load RAG chunks
chunks = pd.read_parquet('data/processed/legal_chunks.parquet')
for chunk in chunks.itertuples():
    # Embed chunk.text with BGE-M3
    # Store in vector DB with chunk.chunk_id, chunk.law_name, chunk.article_number
    pass

# Load training data
train = pd.read_parquet('data/processed/training_source.parquet')
for row in train.itertuples():
    # Format for SILMA-Kashif fine-tuning
    # { "instruction": "...", "input": "...", "output": row.text }
    pass
```

### Summary

| Component | Needed For | Keep? |
|-----------|-----------|-------|
| `.py` files | Regeneration, customization, debugging, future phases | **YES** |
| `.parquet` files | Direct use in RAG/fine-tuning | **YES** |
| `data/analysis/*.json` | Understanding data quality, schema structure | **YES** (optional) |
| `data/checkpoints/*.json` | Resuming interrupted runs | **YES** (optional) |
| `data/reports/*.json` | Validation results, quality assurance | **YES** (optional) |

---

## File Locations

```
c:\Users\IRON LAPTOP\Desktop\Graduation Project\
├── corpus_pipeline/                    # Pipeline code
│   ├── config.py
│   ├── analyzer.py
│   ├── pipeline.py
│   ├── validate.py
│   ├── main.py
│   └── requirements.txt
├── data/
│   ├── processed/                      # Output datasets
│   │   ├── canonical_legal_corpus.parquet
│   │   ├── legal_chunks.parquet
│   │   └── training_source.parquet
│   ├── analysis/                       # Analysis reports
│   │   ├── schema_report.json
│   │   └── data_profile_summary.json
│   ├── checkpoints/                    # Resume points
│   │   └── progress.json
│   └── reports/                        # Validation reports
│       └── validation_report.json
├── fr3on.parquet                       # Input dataset
└── dataflare.parquet                   # Input dataset
```

---

## Key Metrics

| Metric | Value |
|--------|-------|
| Total Input Rows | 7,664 (5,230 FR3ON + 2,434 DataFlare) |
| Total Output Rows | 23,068 (canonical corpus) |
| RAG-Ready Chunks | 19,120 articles |
| Unique Laws | 1,938 |
| Avg Chunk Length | 1,443 characters |
| Arabic Text Validity | 92.3% |
| Pipeline Runtime | ~85 seconds |
| Validation Status | ALL PASSED |

---

## Troubleshooting

### Pipeline Crashes

**Symptom**: Pipeline stops mid-execution  
**Solution**: Re-run `python corpus_pipeline/main.py` — it will resume from checkpoint

### Validation Fails

**Symptom**: Validation report shows FAIL status  
**Solution**: Check `data/reports/validation_report.json` for details on which checks failed

### Arabic Text Detection Issues

**Symptom**: Low Arabic validity ratio  
**Solution**: Adjust `config.py` → `THRESHOLDS["min_arabic_text_ratio"]` (default: 0.70)

### Chunk Integrity Warnings

**Symptom**: `legal_chunks.parquet` shows WARN on chunk_integrity  
**Solution**: This is expected — `legal_chunks` excludes parent documents, so some `parent_chunk_id` references point outside the dataset. Use `canonical_legal_corpus.parquet` for full hierarchy.

---

## Next Steps

### For RAG System

1. Load `data/processed/legal_chunks.parquet`
2. Embed each chunk's `text` field using BGE-M3
3. Store embeddings in vector database (e.g., Qdrant, Milvus, Weaviate)
4. Retrieve relevant chunks by semantic similarity
5. Inject retrieved chunks into SILMA-Kashif prompt

### For Fine-tuning SILMA-Kashif

1. Load `data/processed/training_source.parquet`
2. Format as instruction-tuning dataset:
   ```json
   {
     "instruction": "اشرح المادة X من قانون Y",
     "input": "قانون Y - المادة X",
     "output": "<text from training_source.parquet>"
   }
   ```
3. Fine-tune using standard LLM training pipeline

### For Future QA Generation (Phase 3)

1. Load `data/processed/canonical_legal_corpus.parquet`
2. Filter by `chunk_type="article"` and `is_llm_generated=false`
3. Use LLM to generate questions for each article
4. Store QA pairs with reference to `document_id` + `chunk_id`

---

## Contact & Support

For questions about this pipeline:
- Check `data/analysis/schema_report.json` for data profiling details
- Check `data/reports/validation_report.json` for validation results
- Review `corpus_pipeline/config.py` for all configuration options

---

**Pipeline Version**: v2.0  
**Generated**: 2026-06-09  
**Status**: Production-Ready ✓
