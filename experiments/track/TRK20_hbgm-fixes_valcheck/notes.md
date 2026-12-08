# TRK20 — step 21's HBGM fixes measured on val (RESEARCH_LOG step 22, 2026-11-15)

Pre-registered in RESEARCH_LOG step 22 before any dataset result. Source: commit `deab695` (step 21 / ANA05). Val only, no test run.
Scripted (`run_step22.sh` → `scripts/verify_fixes.py`), 30 s CPU, exit 0, dataset unchanged (`snapshot_compare.log`).
Config fixed: TRK16 + step 20 RI (`kf_sec` 1.0, `ema_sec` True), cache CACHE09. Variants are built from the pulled `hbgm.py` by
reverting fixes (`variants/`); the repo file is not edited.

**Synthetic checks reproduced** in the `surgitrack` env (Python 3.11.15, NumPy 2.4.6, SciPy 1.17.1): `test_hbgm_fixes.py` 15/15 OK
(`unit_tests.log`); `validate_paper_modules.py` 11 PASS / 3 FAIL (`paper_modules_audit.json`), as step 21 reports.

## Val

| run | fixes | val mean | intraop / intracorp / vis | AssA intraop / intracorp / vis | #IDs |
|---|---|---|---|---|---|
| **OLD** (gate) | – | **66.8286** (= TRK16 exactly) | 67.80 / 66.24 / 66.45 | 69.3 / 66.2 / 66.7 | 19 / 82 / 204 |
| **NEW** (as pulled) | A B C | **64.2970** | 64.05 / 61.33 / 67.51 | 61.9 / 56.8 / 68.9 | 20 / 109 / 223 |
| *only A* | A | 66.8437 | 67.82 / 66.25 / 66.47 | | 19 / 83 / 204 |
| *only B* | B | 63.4620 | 64.05 / 58.84 / 67.49 | | 20 / 108 / 224 |
| *only C* | C | 66.8293 | 67.80 / 66.24 / 66.45 | | 19 / 83 / 204 |
| *NEW − A* | B C | 64.2970 | | | 20 / 109 / 223 |
| *NEW − B* | A C | 66.8443 | 67.82 / 66.25 / 66.47 | | 19 / 84 / 204 |
| *NEW − C* | A B | 63.4620 | | | 20 / 108 / 224 |
| NEW on val×25 | A B C | 64.2970 (diff 0.0000) | | | 20 / 109 / 223 |
| *post-hoc diagnostic:* NEW, `lost_sec` 6 | A B C | 66.8443 (also on val×25) | 67.82 / 66.25 / 66.47 | | 19 / 84 / 204 |

Italic rows are report only. The `lost_sec` 6 row was added after seeing the results, to test one explanation; it is not a selection.

- **Gate passes:** OLD reproduces TRK16's val exactly, so the variants are built correctly.
- **Pre-registered rule: NEW < OLD (−2.53) → no automatic choice; goes to the user.**
- **A (assignment) and C (hierarchy) are neutral on val** (+0.02 and +0.00). C removes the one hierarchy violation the old tracker
  had on val (an intracorp ID with two intraop parents; tracker rows and emitted rows both 1 → 0).
- **B (expiry order) causes the whole drop.** With `lost_sec` 6, NEW gives exactly NEW − B. So B's entire effect is the Lost window:
  the old code let a Lost track be re-matched one frame after `lost_sec`, i.e. **6 s at 1 fps but 5.04 s at 25 fps**. Val was tuned
  with an effective 6 s window that test never had. B makes the window 5 s at every frame rate (the paper's value).
- Val prefers the longer window: shortening it splits intracorp/intraop identities (intracorp AssA 66.2 → 52.3, IDs 82 → 108) and
  slightly helps visibility (+1.0; real out-of-view exits end visibility tracks sooner).
- With the fixes, val at 1 fps and val×25 agree exactly (step 20's C2).

No test run.
