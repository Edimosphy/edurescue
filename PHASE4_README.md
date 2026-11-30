# EduRescue - Phase 4 (GeoJSON validation, code matching, map verification)

Run: `python run_phase4.py` (see PHASE4_WINDOWS_POWERSHELL_GUIDE.md).

New files only - no pre-existing file was modified:
- `run_phase4.py` runner
- `src/geo_validation.py`, `src/phase4_audit.py`, `src/phase4_maps.py`, `src/phase4_render.py`, `src/phase4_checks.py`, `src/phase4_integrity.py`, `src/phase4_report.py`
- `data/phase4/` audit CSVs, frozen Phase 3 checksums, test results
- `reports/phase4/` validation report and maps (HTML + PNG)

Phase 5 (EVI) and the dashboard are NOT started.

## About the maps folder
All 21 maps have a PNG screenshot. To keep the download small, only 5 interactive HTML maps are included
(E06, E07, L03, L12, L13). Running `python run_phase4.py` rebuilds all 21 HTML maps and the PNGs on your PC.
