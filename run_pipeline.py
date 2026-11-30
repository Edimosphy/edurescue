"""EduRescue - Phase 3 runner.   Usage:  python run_pipeline.py"""
import sys

from src.data_processing import OUT, run
from src.report_dq import write_report
from src.validation import run_validation

results = run()
validation = run_validation(results)
validation.to_csv(OUT / "validation_results.csv", index=False)
write_report(results, validation)

print("\nVALIDATION RESULTS")
for _, row in validation.iterrows():
    print(("[PASS] " if row.passed else "[FAIL] ") + row.check + (f"  ({row.detail})" if row.detail else ""))
n_fail = int((~validation.passed).sum())
print(f"\n{len(validation) - n_fail}/{len(validation)} checks passed.")
print(f"Files written to: {OUT}")
sys.exit(1 if n_fail else 0)
