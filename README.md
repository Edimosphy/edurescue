# EduRescue

Turning Education Data into Targeted Action for a Better-Educated Africa.

An Africa-focused education intelligence and resource-optimisation platform (Python + Streamlit).
Central workflow: Education Data -> Identify Challenges -> Measure Vulnerability -> Recommend Interventions ->
Match Resources -> Optimise Allocation -> Monitor Outcomes.

## Current project status (read this first)

| Phase | Status |
|---|---|
| Phase 1 - Inspect datasets and GeoJSON | Completed |
| Phase 2 - Project setup | Completed |
| Phase 3 - Clean and integrate data | Completed and approved |
| Phase 4 - GeoJSON, map and rendering validation | **NOT yet complete.** Code corrections are done; Phase 4 is complete only when `python run_phase4.py` finishes with "RESULT: ALL TESTS PASSED" (all 21 maps built, browser tests really run). See `PHASE4_VALIDATION_REPORT.md` |
| Phase 5 - Education Vulnerability Index | Not started |
| Phases 6-12 - Dashboard, country analysis, interventions, optimisation, impact, reports, deployment | Not started |
| Final Streamlit application | **Not completed.** `app.py` is only the Phase 2 starter. Do not run it as the product. |

## What Phase 4 contains

- GeoJSON validation (54 features, `properties.iso_a3` is the join field), country-code matching, coverage audits.
- 21 map definitions (8 exact-year, 13 latest-observation) built from the approved Phase 3 observations.
- `run_phase4.py` runs everything and reports each test as PASSED, FAILED, SKIPPED or BLOCKED.
  Skipped or blocked tests are never counted as passed.

## Windows PowerShell + VS Code instructions

1. Install Python 3.11 or newer from python.org (tick "Add python.exe to PATH").
2. Unzip the project. In VS Code choose File > Open Folder and open the `edurescue-ai` folder.
3. Terminal > New Terminal (it should say PowerShell). Run one line at a time:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-phase4.txt
python -m playwright install chromium
```

If PowerShell refuses to activate the environment, run once `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` and try again.
You should see `(.venv)` at the start of the prompt.

4. Check the new test-reporting logic (takes a second, needs no internet):

```powershell
python test_phase4_status_logic.py
```

5. Build the maps and run all Phase 4 checks (about 3-6 minutes; needs internet for step 3 above only):

```powershell
python run_phase4.py
```

The last line tells you the truth: `ALL TESTS PASSED`, `INCOMPLETE` (some tests skipped/blocked) or `FAILED`.
Do not start the dashboard (`streamlit run app.py`) yet - Phase 5 and the dashboard phases have not been started.

More detail: `PHASE4_WINDOWS_POWERSHELL_GUIDE.md`.

## Folders

- `data/raw/` original datasets, never edited
- `data/processed/` approved Phase 3 outputs, never edited in Phase 4
- `data/phase4/` Phase 4 audit CSV files and test results
- `src/` project code
- `reports/phase4/` Phase 4 report and maps (`maps/index.html` links to all 21 interactive maps)
- `pages/`, `notebooks/` reserved for later phases

See `PROJECT_BRIEF.md` for decisions and rules.
