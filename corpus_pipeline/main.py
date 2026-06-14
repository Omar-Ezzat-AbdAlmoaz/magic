"""
main.py — Orchestrator: Single entry point for the entire Egyptian Legal Corpus Pipeline.

Runs all phases in sequence:
  1. Analyzer (data profiling)
  2. Pipeline (transform, normalize, chunk, integrate, output)
  3. Validation (quality assurance)
"""

import config
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def create_directories():
    """Create all required output directories."""
    dirs = [
        config.OUTPUT_DIR,
        config.ANALYSIS_DIR,
        config.CHECKPOINT_DIR,
        config.REPORTS_DIR,
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        logger.info("Ensured directory: %s", d)


def main():
    """Orchestrate the full pipeline execution."""
    start_time = time.time()

    print()
    print("=" * 70)
    print("  EGYPTIAN LEGAL CORPUS PIPELINE")
    print(f"  Version: {config.PIPELINE_VERSION}")
    print(f"  Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    print()

    # Step 0: Create directories
    logger.info("Step 0: Creating output directories...")
    create_directories()
    print()

    # Step 1: Analyze
    logger.info("=" * 60)
    logger.info("STEP 1: DATA PROFILING (analyzer.py)")
    logger.info("=" * 60)
    t0 = time.time()
    try:
        from analyzer import main as analyzer_main
        analyzer_main()
        analyzer_time = time.time() - t0
        logger.info("Analyzer completed in %.2f seconds", analyzer_time)
    except Exception as e:
        logger.error("Analyzer failed: %s", e, exc_info=True)
        sys.exit(1)
    print()

    # Step 2: Pipeline
    logger.info("=" * 60)
    logger.info("STEP 2: CORPUS PIPELINE (pipeline.py)")
    logger.info("=" * 60)
    t0 = time.time()
    try:
        from pipeline import main as pipeline_main
        unified, chunks, output_info = pipeline_main(use_checkpoint=True)
        pipeline_time = time.time() - t0
        logger.info("Pipeline completed in %.2f seconds", pipeline_time)
    except Exception as e:
        logger.error("Pipeline failed: %s", e, exc_info=True)
        sys.exit(1)
    print()

    # Step 3: Validate
    logger.info("=" * 60)
    logger.info("STEP 3: VALIDATION (validate.py)")
    logger.info("=" * 60)
    t0 = time.time()
    try:
        from validate import main as validate_main
        reports, all_passed = validate_main()
        validate_time = time.time() - t0
        logger.info("Validation completed in %.2f seconds", validate_time)
    except Exception as e:
        logger.error("Validation failed: %s", e, exc_info=True)
        sys.exit(1)
    print()

    # Final summary
    total_time = time.time() - start_time
    print()
    print("=" * 70)
    print("  PIPELINE EXECUTION SUMMARY")
    print("=" * 70)
    print(f"  Analyzer:    {analyzer_time:>8.2f}s")
    print(f"  Pipeline:    {pipeline_time:>8.2f}s")
    print(f"  Validation:  {validate_time:>8.2f}s")
    print(f"  {'─' * 30}")
    print(f"  Total:       {total_time:>8.2f}s")
    print()

    # Output summary from pipeline
    print("  Output Datasets:")
    for name, info in output_info.items():
        size_kb = os.path.getsize(
            info["path"]) / 1024 if os.path.exists(info["path"]) else 0
        print(f"    {name}:")
        print(f"      Path: {info['path']}")
        print(f"      Rows: {info['rows']}")
        print(f"      Size: {size_kb:.1f} KB")
    print()

    # Validation result
    if all_passed:
        print("  Validation: ALL CHECKS PASSED")
    else:
        print("  Validation: SOME CHECKS FAILED — review validation_report.json")
    print()

    print("  Analysis outputs:")
    schema_path = os.path.join(config.ANALYSIS_DIR, "schema_report.json")
    summary_path = os.path.join(
        config.ANALYSIS_DIR, "data_profile_summary.json")
    if os.path.exists(schema_path):
        print(f"    Schema report:  {schema_path}")
    if os.path.exists(summary_path):
        print(f"    Profile summary: {summary_path}")
    print()

    print("  Pipeline completed successfully.")
    print()


if __name__ == "__main__":
    main()
