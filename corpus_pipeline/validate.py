"""
validate.py — Phase 9: Validation & Quality Assurance.

Checks schema compliance, data integrity, Arabic text validity,
chunk consistency, and produces a structured validation report.
"""

import config
import json
import logging
import os
import sys
from collections import Counter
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


REQUIRED_FIELDS = [
    "document_id", "chunk_id", "law_name", "text",
    "chunk_type", "source_dataset", "language", "metadata",
]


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


def check_schema_compliance(df: pd.DataFrame) -> Dict[str, Any]:
    """Verify that all required fields exist and have correct types."""
    logger.info("Checking schema compliance...")
    results = {
        "status": "PASS",
        "checks": [],
        "missing_required_fields": [],
        "field_type_issues": [],
    }

    for field in REQUIRED_FIELDS:
        if field not in df.columns:
            results["missing_required_fields"].append(field)
            results["checks"].append({
                "check": f"required_field_{field}",
                "status": "FAIL",
                "detail": f"Required field '{field}' missing from DataFrame",
            })
        else:
            # Check for null values in required fields
            null_count = int(df[field].isna().sum())
            if null_count > 0:
                results["checks"].append({
                    "check": f"required_field_{field}_nulls",
                    "status": "WARN",
                    "detail": f"Field '{field}' has {null_count} null values ({null_count/len(df)*100:.1f}%)",
                })

    if results["missing_required_fields"]:
        results["status"] = "FAIL"
    elif any(c["status"] == "WARN" for c in results["checks"]):
        if results["status"] != "FAIL":
            results["status"] = "WARN"

    return results


def check_missing_fields(df: pd.DataFrame) -> Dict[str, Any]:
    """Check ratio of missing fields across all records."""
    logger.info("Checking missing fields...")
    total_cells = len(df) * len(df.columns)
    missing_cells = int(df.isna().sum().sum())
    missing_ratio = missing_cells / total_cells if total_cells > 0 else 0

    threshold = config.THRESHOLDS["max_missing_fields_ratio"]
    status = "PASS" if missing_ratio <= threshold else "FAIL"

    return {
        "status": status,
        "total_cells": total_cells,
        "missing_cells": missing_cells,
        "missing_ratio": float(round(missing_ratio, 4)),
        "threshold": threshold,
        "detail": (
            f"Missing fields: {missing_cells}/{total_cells} "
            f"({missing_ratio*100:.2f}%) — threshold: {threshold*100:.0f}%"
        ),
    }


def check_empty_text(df: pd.DataFrame) -> Dict[str, Any]:
    """Check ratio of empty text fields."""
    logger.info("Checking empty text fields...")
    if "text" not in df.columns:
        return {"status": "FAIL", "detail": "No 'text' column found"}

    total = len(df)
    empty_texts = int((df["text"].astype(str).str.strip() == "").sum())
    empty_ratio = empty_texts / total if total > 0 else 0

    threshold = config.THRESHOLDS["max_empty_text_ratio"]
    status = "PASS" if empty_ratio <= threshold else "FAIL"

    return {
        "status": status,
        "total_text_fields": total,
        "empty_text_count": empty_texts,
        "empty_ratio": float(round(empty_ratio, 4)),
        "threshold": threshold,
        "detail": (
            f"Empty texts: {empty_texts}/{total} "
            f"({empty_ratio*100:.2f}%) — threshold: {threshold*100:.0f}%"
        ),
    }


def check_duplicates(df: pd.DataFrame) -> Dict[str, Any]:
    """Check for duplicate document_id and chunk_id values.

    These should be unique per the canonical schema.
    """
    logger.info("Checking for duplicate IDs...")
    results = {"status": "PASS", "duplicate_checks": {}}

    for id_field in ["chunk_id", "document_id"]:
        if id_field not in df.columns:
            results["duplicate_checks"][id_field] = {
                "status": "FAIL",
                "detail": f"Field '{id_field}' not found",
            }
            continue

        dup_count = int(df[id_field].duplicated().sum())
        dup_ratio = dup_count / len(df) if len(df) > 0 else 0
        threshold = config.THRESHOLDS["max_duplicate_ratio"]

        if dup_count > 0:
            # Find which IDs are duplicated
            dup_ids = df[df[id_field].duplicated(
                keep=False)][id_field].unique().tolist()
            # chunk_id must be unique; document_id is a grouping key, duplicates are expected
            is_strict = (id_field == "chunk_id")
            if is_strict:
                status = "FAIL" if dup_ratio > threshold else "WARN"
            else:
                status = "INFO"
            detail = (
                f"{dup_count} duplicate {id_field} values "
                f"({dup_ratio*100:.2f}%), threshold: {threshold*100:.0f}%. "
                f"Sample: {dup_ids[:5]}"
            )
            if not is_strict:
                detail += " (document_id is a grouping key, duplicates expected)"
        else:
            status = "PASS"
            detail = "No duplicates found"

        results["duplicate_checks"][id_field] = {
            "status": status,
            "duplicate_count": dup_count,
            "duplicate_ratio": float(round(dup_ratio, 4)),
            "threshold": threshold,
            "detail": detail,
        }

        # Only chunk_id failures affect overall status
        if id_field == "chunk_id":
            if status == "FAIL":
                results["status"] = "FAIL"
            elif status == "WARN" and results["status"] not in ("FAIL",):
                results["status"] = "WARN"

    return results


def check_arabic_text_validity(df: pd.DataFrame) -> Dict[str, Any]:
    """Verify Arabic text ratio meets minimum threshold."""
    logger.info("Checking Arabic text validity...")
    if "text" not in df.columns:
        return {"status": "FAIL", "detail": "No 'text' column found"}

    threshold = config.THRESHOLDS["min_arabic_text_ratio"]
    texts = df["text"].dropna().astype(str)

    valid_count = 0
    invalid_samples = []
    for idx, text in texts.items():
        if is_valid_arabic_text(text, threshold):
            valid_count += 1
        else:
            if len(invalid_samples) < 10:
                invalid_samples.append({
                    "row_index": int(idx),
                    "text_preview": text[:100],
                })

    total_checked = len(texts)
    valid_ratio = valid_count / total_checked if total_checked > 0 else 0
    status = "PASS" if valid_ratio >= threshold else "FAIL"

    return {
        "status": status,
        "total_checked": total_checked,
        "valid_count": valid_count,
        "valid_ratio": float(round(valid_ratio, 4)),
        "threshold": threshold,
        "invalid_samples": invalid_samples[:5],
        "detail": (
            f"Arabic text validity: {valid_count}/{total_checked} "
            f"({valid_ratio*100:.1f}%) valid — threshold: {threshold*100:.0f}%"
        ),
    }


def check_chunk_integrity(df: pd.DataFrame) -> Dict[str, Any]:
    """Verify chunk hierarchy: parent_chunk_id references are valid."""
    logger.info("Checking chunk integrity...")
    results = {"status": "PASS", "checks": []}

    if "parent_chunk_id" not in df.columns:
        results["checks"].append({
            "check": "parent_chunk_id_exists",
            "status": "FAIL",
            "detail": "parent_chunk_id column missing",
        })
        return results

    if "chunk_id" not in df.columns:
        results["checks"].append({
            "check": "chunk_id_exists",
            "status": "FAIL",
            "detail": "chunk_id column missing",
        })
        return results

    # Get all chunk_ids
    all_chunk_ids = set(df["chunk_id"].dropna().unique())

    # Find all parent_chunk_id references that are not null
    parent_refs = df["parent_chunk_id"].dropna()
    parent_refs = parent_refs[parent_refs != ""]

    # Orphaned chunks: parent_chunk_id set but parent not in dataset
    orphaned = []
    for idx, parent_id in parent_refs.items():
        if parent_id not in all_chunk_ids:
            orphaned.append({
                "row_index": int(idx),
                "chunk_id": str(df.loc[idx, "chunk_id"]) if "chunk_id" in df.columns else "?",
                "missing_parent": parent_id,
            })

    if orphaned:
        results["status"] = "WARN"
        results["checks"].append({
            "check": "orphaned_chunks",
            "status": "WARN",
            "orphaned_count": len(orphaned),
            "sample_orphaned": orphaned[:5],
            "detail": f"{len(orphaned)} chunks reference non-existent parents",
        })
    else:
        results["checks"].append({
            "check": "orphaned_chunks",
            "status": "PASS",
            "detail": "All parent_chunk_id references are valid",
        })

    # Check chunk_id uniqueness across all records
    dup_chunk_ids = df["chunk_id"].duplicated().sum()
    if dup_chunk_ids > 0:
        results["checks"].append({
            "check": "unique_chunk_ids",
            "status": "FAIL",
            "duplicate_count": int(dup_chunk_ids),
            "detail": f"{dup_chunk_ids} duplicate chunk_id values found",
        })
        results["status"] = "FAIL"

    return results


def validate_dataset(
    df: pd.DataFrame,
    dataset_name: str,
    thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Run all validation checks on a dataset.

    Args:
        df: DataFrame to validate.
        dataset_name: Label for reporting.
        thresholds: Optional override for validation thresholds.

    Returns:
        Validation report dict.
    """
    logger.info("Validating %s dataset (%d rows)...", dataset_name, len(df))

    checks = {}

    # 1. Schema compliance
    checks["schema_compliance"] = check_schema_compliance(df)

    # 2. Missing fields ratio
    checks["missing_fields"] = check_missing_fields(df)

    # 3. Empty text check
    checks["empty_text"] = check_empty_text(df)

    # 4. Duplicate detection
    checks["duplicates"] = check_duplicates(df)

    # 5. Arabic text validity
    checks["arabic_validity"] = check_arabic_text_validity(df)

    # 6. Chunk integrity (if chunks dataset)
    has_parent_refs = "parent_chunk_id" in df.columns and df["parent_chunk_id"].notna(
    ).sum() > 0
    if has_parent_refs:
        checks["chunk_integrity"] = check_chunk_integrity(df)
    else:
        checks["chunk_integrity"] = {
            "status": "SKIP",
            "detail": "No parent_chunk_id references to check",
        }

    # Determine overall status
    statuses = [c["status"] for c in checks.values()]
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "WARN" in statuses:
        overall = "WARN"
    else:
        overall = "PASS"

    report = {
        "dataset_name": dataset_name,
        "overall_status": overall,
        "rows_validated": int(len(df)),
        "checks": checks,
        "thresholds_used": {k: v for k, v in config.THRESHOLDS.items()},
    }

    return report


def print_validation_summary(report: Dict[str, Any]):
    """Print a human-readable validation summary."""
    name = report["dataset_name"]
    status = report["overall_status"]
    rows = report["rows_validated"]

    print()
    print("-" * 60)
    print(f"VALIDATION: {name}")
    print(f"  Status: {status}")
    print(f"  Rows:   {rows}")
    print("-" * 60)

    for check_name, check_result in report["checks"].items():
        status_icon = {
            "PASS": "  OK",
            "WARN": " WARN",
            "FAIL": " FAIL",
            "SKIP": " SKIP",
        }.get(check_result.get("status", "?"), "  ??")

        detail = check_result.get("detail", "")
        print(f"  [{status_icon}] {check_name}")
        if detail:
            print(f"           {detail}")

    print()


def main():
    """Run validation on all output datasets."""
    logger.info("=" * 60)
    logger.info("PHASE 9: VALIDATION")
    logger.info("=" * 60)

    os.makedirs(config.REPORTS_DIR, exist_ok=True)

    datasets_to_validate = [
        ("canonical_legal_corpus", os.path.join(
            config.OUTPUT_DIR, "canonical_legal_corpus.parquet")),
        ("legal_chunks", os.path.join(config.OUTPUT_DIR, "legal_chunks.parquet")),
        ("training_source", os.path.join(
            config.OUTPUT_DIR, "training_source.parquet")),
    ]

    all_reports = {}
    all_passed = True

    for name, path in datasets_to_validate:
        if not os.path.exists(path):
            logger.warning("Dataset not found: %s", path)
            all_reports[name] = {
                "dataset_name": name,
                "overall_status": "SKIP",
                "detail": f"File not found: {path}",
            }
            continue

        df = pd.read_parquet(path)
        report = validate_dataset(df, name)
        all_reports[name] = report
        print_validation_summary(report)

        if report["overall_status"] == "FAIL":
            all_passed = False

    # Save combined report
    report_path = os.path.join(config.REPORTS_DIR, "validation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(all_reports, f, ensure_ascii=False, indent=2, default=str)
    logger.info("Validation report saved to: %s", report_path)

    print("=" * 60)
    if all_passed:
        print("VALIDATION: ALL DATASETS PASSED")
    else:
        print("VALIDATION: SOME DATASETS FAILED — check report for details")
    print("=" * 60)

    return all_reports, all_passed


if __name__ == "__main__":
    main()
