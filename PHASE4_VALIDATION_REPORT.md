# EduRescue - Phase 4 Validation Report (round 3: reproducibility test correction)

**Status: waiting for your re-run.** The P3-REPRO failure is explained and the test is corrected, but I have **not** seen a full Phase 4 run after the correction. Phase 4 is approved only when `python run_phase4.py` on your PC ends with `RESULT: ALL TESTS PASSED`. That run also rewrites this report with its own numbers.

## 1. What you reported (not something I could check myself)
Your Windows run built all 21 interactive maps and gave 282 passed, 1 failed, 0 skipped, 0 blocked. The one failure was `P3-REPRO` (19 Phase 3 files "differ", while the Phase 3 pipeline still passed 27/27). Your 21 maps were not uploaded, so I have not seen them. This ZIP contains only the 5 maps from the earlier package. **Do not replace your project folder with it** (see section 8).

## 2. Why the 19 files differed
The old test compared raw SHA-256 hashes of each approved file and its regenerated copy. Phase 3 writes its files with `pandas.to_csv(...)` and the report with ordinary text writes, with no line-ending setting. They therefore use the computer's default: **LF on the approved files, CRLF (`\r\n`) on Windows**. The approved folder has exactly 19 output files (20 entries including `.gitkeep`, which is ignored), and all 19 contain only LF line endings (counted byte by byte). So every one of them gets a different hash on Windows, even when the contents are identical.

What I verified (Linux, here):
- Regenerating Phase 3 gave **19 of 19 byte-identical** files and 27/27 checks.
- When I converted the regenerated copies to CRLF the way Windows does, the old strict test failed on **exactly 19 of 19** files, and after converting CRLF to LF in memory **0** differences remained.

This reproduces your symptom, but it is a simulation. The proof on your own computer is `data/phase4/phase3_reproduction_audit.csv` after your next run.

## 3. The correction (minimal)
Only the reproducibility comparison changed (`src/phase4_checks.py`, called from `run_phase4.py`). Each regenerated file is classified, strictest first:
1. identical SHA-256 -> **IDENTICAL**
2. identical SHA-256 after converting CRLF to LF **in memory** (nothing else changed; lone CR characters are not touched) -> **EQUIVALENT - line endings only**
3. anything else -> **DIFFERENT**, with the first differing line shown. Missing and extra files are also failures.

Row order is **not** ignored and duplicate rows are **not** collapsed: all Phase 3 outputs are deterministic sorted files, so order is meaningful, and I found no evidence of ordering differences. Encoding, BOM, header, values, missing values, trailing spaces and row counts are all compared strictly.
`P3-REPRO` passes only if the pipeline exits cleanly, reports 27/27, and every file is IDENTICAL or line-endings-only. It is not forced and not removed. If `--skip-reproduce` is used it is now recorded as SKIPPED (before, it was silently absent).
For every CSV the audit also reads each cell as text (nothing converted, empty cells stay empty) and records row counts, column equality, empty-cell counts and the number of different cells.

## 4. Evidence the correction works
`python test_phase3_reproduction_compare.py` -> **16/16 passed**, using copies of the approved files:
- exact copy -> all 19 IDENTICAL; all 19 converted to CRLF -> all 19 "line endings only", strict hash differs for all 19, 0 different cells;
- each of these is detected as DIFFERENT: changed value, deleted row, extra row, duplicated row, reordered rows, changed header, missing value turned into 0, added BOM, trailing whitespace, lone CR;
- missing file = MISSING, extra file = EXTRA, neither accepted;
- the approved files were unchanged by the test.
`python test_phase4_status_logic.py` -> **8/8 still passing.**

## 5. Evidence that original and Phase 3 data are unchanged (checked in this session)
| Check | Result |
|---|---|
| 6 raw source files vs your uploads | byte-identical (SHA-256, also in Phase 3 and Phase 4 archives) |
| 46 baseline files | 45 byte-identical + 1 approved change (root `README.md`, unchanged since last round) |
| All approved Phase 3 outputs | byte-identical to the Phase 3 archive |
| Phase 3 validation | 27/27 passed |
| Phase 3 re-run in temporary copy (Linux) | 19/19 byte-identical, 27/27 |
| This round touched | no raw file, no Phase 3 output, no GeoJSON, no map |

## 6. Preserved from earlier rounds
Honest PASSED/FAILED/SKIPPED/BLOCKED reporting, package tests PKG-1..5, REU/SHN exclusion, MUS/SYC separate treatment, ESH/MYT without data, zeros distinct from missing, exact-year vs latest maps, `pre_primary_age_UNVERIFIED` diagnostic-only. Phase 5 and the EVI have not been started.

## 7. Files modified or added this round
Modified: `src/phase4_checks.py`, `run_phase4.py`, `PHASE4_WINDOWS_POWERSHELL_GUIDE.md`, this report (also copied to `reports/phase4/`).
Added: `test_phase3_reproduction_compare.py`. New output on your next run: `data/phase4/phase3_reproduction_audit.csv`.
`README.md` was deliberately not touched this round.

## 8. How to apply and re-run on Windows
Safest: unzip **`edurescue-ai-phase4-reproducibility-patch.zip`** into your existing `edurescue-ai` folder and choose "Replace" for the 6 files. It only contains those files, so your 21 maps are not touched. Then, in PowerShell inside the project folder:
```powershell
.venv\Scripts\Activate.ps1
python test_phase4_status_logic.py
python test_phase3_reproduction_compare.py
python run_phase4.py
```
Expected: 8/8, 16/16, and a final line `RESULT: ALL TESTS PASSED`. If not, send me the last 30 lines and `data\phase4\phase3_reproduction_audit.csv`.

## 9. Limits
No full pipeline run here (plotly and shapely unavailable offline); your 21 maps and browser results are as you reported them; the Windows explanation is demonstrated by simulation until your audit file confirms it.
