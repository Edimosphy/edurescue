"""
EduRescue - Phase 5 Runner
Executes Phase 3 input inspection, calculates the Education Vulnerability Index (EVI),
runs sensitivity analysis, and writes outputs to data/processed/ and reports/phase5/.
"""

from pathlib import Path
from src.vulnerability import build_phase5_evi


def main() -> None:
    project_root = Path(__file__).resolve().parent
    print("=== EduRescue: Starting Phase 5 (Education Vulnerability Index) ===")
    results = build_phase5_evi(project_root)

    audit_df = results["audit_df"]
    gender_level_audit_df = results["gender_level_audit_df"]
    audit_summary = results["audit_summary"]
    evi_df = results["evi_df"]
    corr_df = results["corr_df"]

    print("\n--- 1. Phase 3 Input Audit ---")
    print(audit_df[["file_name", "rows", "columns", "duplicate_keys", "missing_cells"]].to_string(index=False))

    print("\n--- 1b. Gender Same-Year Pairs Audit ---")
    print(
        f"Rows: {audit_summary['gender_rows']} | Columns: {audit_summary['gender_cols']} | "
        f"Duplicate (iso3, level): {audit_summary['gender_duplicate_iso3_level']}"
    )
    print(f"Unique raw level labels: {audit_summary['gender_unique_raw_levels']}")
    print(
        f"Countries with >=1 valid gender pair: {audit_summary['countries_with_valid_gender']} | "
        f"Countries with valid LAYS: {audit_summary['countries_with_valid_lays']}"
    )
    print(gender_level_audit_df.to_string(index=False))

    print("\n--- 2. Primary EVI Coverage Breakdown ---")
    print(evi_df["evi_coverage_status"].value_counts().to_string())

    print("\n--- 3. Primary EVI Category Breakdown ---")
    print(evi_df["evi_category"].value_counts().to_string())

    print("\n--- 4. Temporal Compatibility Breakdown ---")
    print(evi_df["temporal_compatibility"].value_counts().to_string())

    print("\n--- 5. Sensitivity Analysis (Spearman Correlation vs Primary EVI) ---")
    print(corr_df.to_string(index=False))

    print("\n--- Outputs Written ---")
    print(f"EVI Scores         : {results['evi_path']}")
    print(f"EVI Sensitivity    : {results['sens_path']}")
    print(f"Input Audit        : {results['audit_path']}")
    print(f"Gender Level Audit : {results['gender_audit_path']}")
    print(f"Phase 5 Report     : {results['report_path']}")
    print("=== Phase 5 Complete ===")


if __name__ == "__main__":
    main()