"""
analyzer.py — Phase 1: Data Profiling & Schema Report.

Loads both parquet files, detects schema, identifies quality issues,
and outputs structured analysis reports as JSON.
"""

import config
import json
import logging
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

# Add parent directory to path so we can import config
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def is_hashable(val):
    """Check if a value is hashable (safe for nunique/duplicated checks)."""
    try:
        hash(val)
        return True
    except TypeError:
        return False


def check_text_corruption(text):
    """Check a text string for signs of corruption.

    Returns a dict with boolean flags for each corruption type.
    """
    if not isinstance(text, str):
        return {"null_bytes": False, "truncated": False, "encoding_issues": False}

    issues = {}
    # Null bytes
    issues["null_bytes"] = "\x00" in text

    # Truncated: ends with incomplete sentence (no Arabic sentence-ending punctuation)
    stripped = text.strip()
    if len(stripped) > 50:
        ends_with_punctuation = stripped[-1] in (
            ".", "!", "?", "،", "؛", ".", ":", "\n",
            "\u061f",  # Arabic question mark
            "\u060c",  # Arabic comma
            "\u061b",  # Arabic semicolon
        )
        issues["truncated"] = not ends_with_punctuation
    else:
        issues["truncated"] = False

    # Encoding: try to detect non-UTF8 decodable sequences
    issues["encoding_issues"] = False
    try:
        text.encode("utf-8").decode("utf-8")
    except (UnicodeDecodeError, UnicodeEncodeError):
        issues["encoding_issues"] = True

    return issues


def analyze_dataset(df, name):
    """Analyze a single dataset and return a profile dict."""
    logger.info("Analyzing %s dataset (shape: %s)", name, df.shape)

    profile = {
        "dataset_name": name,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "memory_mb": float(round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2)),
        "column_profiles": {},
        "missing_summary": {},
        "corruption_summary": {},
        "duplicate_summary": {},
        "text_statistics": {},
    }

    # Per-column profiling
    for col in df.columns:
        col_profile = {
            "dtype": str(df[col].dtype),
            "null_count": int(df[col].isna().sum()),
            "null_pct": float(round((df[col].isna().sum() / len(df)) * 100, 2)),
            "sample_non_null": None,
        }

        non_null = df[col].dropna()
        if len(non_null) > 0:
            sample = non_null.iloc[0]
            # Convert to string for JSON serialization
            if isinstance(sample, (dict, list, np.ndarray)):
                try:
                    col_profile["sample_non_null"] = str(sample)[:200]
                except Exception:
                    col_profile["sample_non_null"] = "<unserializable>"
            else:
                col_profile["sample_non_null"] = str(sample)[:200]

            # Unique count (skip unhashable types)
            try:
                col_profile["unique_values"] = int(df[col].nunique())
            except TypeError:
                col_profile["unique_values"] = "N/A (unhashable type)"

        profile["column_profiles"][col] = col_profile

    # Missing value summary
    missing_counts = df.isna().sum()
    missing_pcts = (df.isna().sum() / len(df)) * 100
    for col in df.columns:
        if missing_counts[col] > 0:
            profile["missing_summary"][col] = {
                "count": int(missing_counts[col]),
                "pct": float(round(missing_pcts[col], 2)),
            }

    # Duplicate detection — exclude unhashable columns
    hashable_cols = [
        c for c in df.columns
        if df[c].apply(lambda x: isinstance(x, (str, int, float, bool, type(None), np.integer, np.floating))).all()
    ]
    if len(hashable_cols) == len(df.columns):
        profile["duplicate_summary"]["all_columns_duplicates"] = int(
            df.duplicated().sum())
    else:
        profile["duplicate_summary"]["unhashable_columns"] = [
            c for c in df.columns if c not in hashable_cols
        ]
        if hashable_cols:
            hashable_df = df[hashable_cols]
            profile["duplicate_summary"]["hashable_columns_duplicates"] = int(
                hashable_df.duplicated().sum()
            )

    # Text corruption analysis
    text_cols = [c for c in df.columns if df[c].dtype in ("object", "string")]
    total_corruption = Counter()
    for col in text_cols:
        corruption_flags = df[col].dropna().apply(
            lambda x: check_text_corruption(x) if isinstance(x, str) else {}
        )
        col_corruption = {
            "null_bytes": int(corruption_flags.apply(lambda x: x.get("null_bytes", False)).sum()),
            "truncated": int(corruption_flags.apply(lambda x: x.get("truncated", False)).sum()),
            "encoding_issues": int(corruption_flags.apply(lambda x: x.get("encoding_issues", False)).sum()),
        }
        total_corruption.update(col_corruption)
        profile["corruption_summary"][col] = col_corruption

    profile["corruption_summary"]["total"] = dict(total_corruption)

    # Text statistics (for string columns)
    for col in text_cols:
        lengths = df[col].dropna().astype(str).str.len()
        profile["text_statistics"][col] = {
            "min_length": int(lengths.min()) if len(lengths) > 0 else 0,
            "max_length": int(lengths.max()) if len(lengths) > 0 else 0,
            "mean_length": float(round(lengths.mean(), 1)) if len(lengths) > 0 else 0,
            "median_length": float(round(lengths.median(), 1)) if len(lengths) > 0 else 0,
            "total_empty_strings": int((df[col].astype(str).str.strip() == "").sum()),
        }

    return profile


def compare_datasets(df_fr3on, df_dataflare):
    """Compare structures of both datasets and return a comparison dict."""
    comparison = {
        "fr3on_rows": int(len(df_fr3on)),
        "dataflare_rows": int(len(df_dataflare)),
        "total_combined": int(len(df_fr3on) + len(df_dataflare)),
        "shared_columns": [],
        "fr3on_only_columns": [],
        "dataflare_only_columns": [],
    }

    fr3on_cols = set(df_fr3on.columns)
    dataflare_cols = set(df_dataflare.columns)

    comparison["shared_columns"] = sorted(fr3on_cols & dataflare_cols)
    comparison["fr3on_only_columns"] = sorted(fr3on_cols - dataflare_cols)
    comparison["dataflare_only_columns"] = sorted(dataflare_cols - fr3on_cols)

    return comparison


def analyze_fr3on_metadata(df_fr3on):
    """Perform deep analysis of fr3on metadata dict."""
    logger.info("Analyzing fr3on metadata structure...")

    if "metadata" not in df_fr3on.columns:
        return {"error": "No metadata column found"}

    analysis = {}

    # Extract document titles
    titles = df_fr3on["metadata"].apply(
        lambda x: x.get("document_title", "") if isinstance(x, dict) else ""
    )
    analysis["unique_document_titles"] = int(titles.nunique())
    analysis["top_document_titles"] = (
        titles.value_counts().head(20).to_dict()
    )
    analysis["document_titles"] = sorted(titles.dropna().unique().tolist())

    # Legal domains
    domains = df_fr3on["metadata"].apply(
        lambda x: x.get("legal_domain", "") if isinstance(x, dict) else ""
    )
    analysis["legal_domains"] = domains.value_counts().to_dict()

    # Article numbers
    articles = df_fr3on["metadata"].apply(
        lambda x: str(x.get("article_number", "")
                      ) if isinstance(x, dict) else ""
    )
    analysis["unique_article_numbers"] = int(articles.nunique())
    analysis["sample_article_numbers"] = sorted(
        articles.unique().tolist())[:50]

    # Question types
    qtypes = df_fr3on["metadata"].apply(
        lambda x: x.get("question_type", "") if isinstance(x, dict) else ""
    )
    analysis["question_types"] = qtypes.value_counts().to_dict()

    return analysis


def analyze_dataflare_text_structure(df_dataflare):
    """Analyze text structure of dataflare for chunking readiness."""
    logger.info("Analyzing dataflare text structure...")

    if "text" not in df_dataflare.columns:
        return {"error": "No text column found"}

    analysis = {}

    # Count article markers in text
    article_marker_counts = df_dataflare["text"].str.count(r"المادة\s+\d+")
    analysis["total_article_markers_found"] = int(article_marker_counts.sum())
    analysis["avg_articles_per_document"] = float(
        round(article_marker_counts.mean(), 1)
    )
    analysis["docs_with_zero_articles"] = int(
        (article_marker_counts == 0).sum())
    analysis["docs_with_1_plus_articles"] = int(
        (article_marker_counts >= 1).sum())

    # "مادة" short form
    mada_counts = df_dataflare["text"].str.count(r"مادة\s+\d+")
    analysis["total_mada_markers_found"] = int(mada_counts.sum())

    # Category distribution
    cats = df_dataflare["categories"].explode()
    analysis["unique_categories"] = int(cats.nunique())
    analysis["top_categories"] = (
        cats.value_counts().head(30).to_dict()
    )

    return analysis


def main():
    """Main entry point: run full analysis and save reports."""
    logger.info("=" * 60)
    logger.info("PHASE 1: DATA PROFILING")
    logger.info("=" * 60)

    # Create output directory
    os.makedirs(config.ANALYSIS_DIR, exist_ok=True)

    # Load datasets
    logger.info("Loading fr3on from: %s", config.FR3ON_PATH)
    df_fr3on = pd.read_parquet(config.FR3ON_PATH)
    logger.info("Loaded fr3on: %d rows, %d columns",
                len(df_fr3on), len(df_fr3on.columns))

    logger.info("Loading dataflare from: %s", config.DATAFLAIRE_PATH)
    df_dataflare = pd.read_parquet(config.DATAFLAIRE_PATH)
    logger.info("Loaded dataflare: %d rows, %d columns",
                len(df_dataflare), len(df_dataflare.columns))

    # Profile both datasets
    fr3on_profile = analyze_dataset(df_fr3on, "fr3on")
    dataflare_profile = analyze_dataset(df_dataflare, "dataflare")

    # Deep analysis
    fr3on_deep = analyze_fr3on_metadata(df_fr3on)
    dataflare_deep = analyze_dataflare_text_structure(df_dataflare)

    # Comparison
    comparison = compare_datasets(df_fr3on, df_dataflare)

    # Build schema report
    schema_report = {
        "pipeline_version": config.PIPELINE_VERSION,
        "analysis_timestamp": pd.Timestamp.now().isoformat(),
        "datasets": {
            "fr3on": fr3on_profile,
            "dataflare": dataflare_profile,
        },
        "cross_dataset_comparison": comparison,
        "fr3on_deep_analysis": fr3on_deep,
        "dataflare_deep_analysis": dataflare_deep,
        "recommended_chunking_strategy": {
            "fr3on": "Already at article level (qa_pair chunks). No further chunking needed.",
            "dataflare": (
                f"Document-level text with ~{dataflare_deep.get('avg_articles_per_document', '?')} "
                f"articles per document on average. "
                f"Apply regex splitting on 'المادة' / 'مادة' markers."
            ),
        },
    }

    # Save schema report
    report_path = os.path.join(config.ANALYSIS_DIR, "schema_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(schema_report, f, ensure_ascii=False, indent=2, default=str)
    logger.info("Schema report saved to: %s", report_path)

    # Also save a human-readable summary
    summary_path = os.path.join(
        config.ANALYSIS_DIR, "data_profile_summary.json")
    summary = {
        "pipeline_version": config.PIPELINE_VERSION,
        "timestamp": pd.Timestamp.now().isoformat(),
        "fr3on_rows": len(df_fr3on),
        "dataflare_rows": len(df_dataflare),
        "fr3on_columns": list(df_fr3on.columns),
        "dataflare_columns": list(df_dataflare.columns),
        "fr3on_unique_laws": fr3on_deep.get("unique_document_titles", 0),
        "dataflare_unique_laws": int(df_dataflare["law_name"].nunique()),
        "dataflare_unique_categories": dataflare_deep.get("unique_categories", 0),
        "dataflare_total_article_markers": dataflare_deep.get("total_article_markers_found", 0),
        "fr3on_legal_domains": fr3on_deep.get("legal_domains", {}),
        "dataflare_duplicates_removed": dataflare_profile.get("duplicate_summary", {}),
        "fr3on_no_missing_values": len(fr3on_profile.get("missing_summary", {})) == 0,
        "dataflare_no_missing_values": len(dataflare_profile.get("missing_summary", {})) == 0,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    logger.info("Profile summary saved to: %s", summary_path)

    # Print console summary
    print()
    print("=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)
    print(
        f"  fr3on:         {len(df_fr3on):>6} rows, {len(df_fr3on.columns)} columns")
    print(
        f"  dataflare:     {len(df_dataflare):>6} rows, {len(df_dataflare.columns)} columns")
    print(f"  Total:         {len(df_fr3on) + len(df_dataflare):>6} rows")

    missing_f = len(fr3on_profile.get("missing_summary", {}))
    missing_d = len(dataflare_profile.get("missing_summary", {}))
    print(f"  Missing values: fr3on={missing_f}, dataflare={missing_d}")

    # Duplicate info
    dup_info = dataflare_profile.get("duplicate_summary", {})
    if "hashable_columns_duplicates" in dup_info:
        print(
            f"  Dataflare duplicates (text+law_name): {dup_info['hashable_columns_duplicates']}")

    print(
        f"  fr3on unique laws:      {fr3on_deep.get('unique_document_titles', '?')}")
    print(
        f"  dataflare unique laws:  {dataflare_deep.get('unique_categories', '?')} categories")
    print(
        f"  dataflare article markers: {dataflare_deep.get('total_article_markers_found', '?')}")
    print()

    return schema_report


if __name__ == "__main__":
    main()
