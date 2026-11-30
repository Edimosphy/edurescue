# Phase 4 - how to run it on Windows (PowerShell in VS Code)

You do NOT need to write any code. Just copy each command, paste it into the VS Code terminal, press Enter.

## One-time setup
1. Unzip `edurescue-ai-phase4-corrections.zip`. Open the folder **edurescue-ai** in VS Code (File > Open Folder).
2. Open a terminal: Terminal > New Terminal (make sure it says PowerShell).
3. Run these, one at a time:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-phase4.txt
python -m playwright install chromium
```
If PowerShell refuses to activate: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then repeat the activate line.
You should see `(.venv)` at the start of the prompt.

## Run Phase 4
```powershell
python run_phase4.py
```
It takes about 3-6 minutes. It builds all 21 interactive maps into `reports\phase4\maps\` and runs every test.
At the end it prints one line such as `Phase 4 tests: 300 passed, 0 failed, 0 skipped, 0 blocked` and then ONE of:
- `RESULT: ALL TESTS PASSED` - nothing was skipped or blocked.
- `RESULT: INCOMPLETE` - some tests did not run. They are shown as SKIPPED/BLOCKED and are NEVER counted as passed.
- `RESULT: FAILED` - at least one executed test failed; see `data\phase4\phase4_test_results.csv`.

Optional quick version without the browser test: `python run_phase4.py --no-browser`.
Every browser test is then reported as SKIPPED and the result is INCOMPLETE - it cannot be used to approve Phase 4.

If it says `STOP: these required Python packages are not installed`, run `pip install -r requirements-phase4.txt`.
If browser tests are BLOCKED, run `python -m playwright install chromium` and run `python run_phase4.py` again.

Quick self-tests (no internet needed): `python test_phase4_status_logic.py` (expects 8/8) and `python test_phase3_reproduction_compare.py` (expects 16/16).

After the run, open `data\phase4\phase3_reproduction_audit.csv`: it lists every Phase 3 output file with its comparison result (IDENTICAL, EQUIVALENT - line endings only, or DIFFERENT). On Windows you should see "EQUIVALENT - line endings only" for the files whose bytes differ only by Windows line endings.

Note: the 21 map files are large (about 7 MB each) because each one carries the full GeoJSON. That is why the earlier ZIP could not hold all of them.

## Where to look
- `reports\phase4\PHASE4_VALIDATION_REPORT.md` - the main report (open in VS Code, press Ctrl+Shift+V for a nice preview)
- `reports\phase4\maps\index.html` - double-click to see all maps (needs internet for an invisible background file)
- `data\phase4\` - all audit CSV files; `phase4_test_results.csv` lists every test

## Colours on the maps
Grey = no observation (missing, NOT zero). Magenta = genuine reported zero. Viridis (purple-yellow) = value.
Maps titled "LATEST" show different years for different countries - the year is printed on each country.

## Safety
Phase 4 only READS the Phase 3 and raw files. At the start and end it compares every old file with a saved
SHA-256 fingerprint (`data\phase4\phase3_baseline_checksums.csv`) and reports any change.
Do not run `python run_pipeline.py` unless you want to regenerate Phase 3 (it gives identical results).
