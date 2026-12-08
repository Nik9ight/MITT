# ANA05 — HBGM priority fixes

Date: 2026-11-15. Source baseline: commit `f8cf573694b7a29b6e5f25c24139be8d10c2b536`.
Scope: deterministic synthetic checks; no dataset, learned weights, caches, or test-set evaluation.

## Changes

- Bank reparenting starts fresh visibility/intracorporeal IDs. Initial allocation keeps fresh child IDs; Lost-holder merges inherit all three holder IDs. Existing history is immutable. The same helper covers overflow, class-consensus, and recovery-conflict paths.
- Lost tracks expire before association, using `current_frame - last_match > lost_sec * fps`. The exact boundary remains eligible. Newly Lost tracks are checked again after matching, and expiry runs between keyframes.
- Assignment maximizes eligible-match cardinality, then minimizes cost. Only finite costs strictly below threshold are eligible. Dummy unmatched choices and infinite forbidden edges are part of the solve; rectangular matrices put the smaller side on rows.

## Evidence

| Check group | Before | After |
|---|---:|---:|
| Original 14-check module audit | 7 pass / 7 fail | 11 pass / 3 fail |
| Focused regression suite | Not previously present | 15 tests pass |

The remaining audit failures concern Lost direction-only recovery (bank off/on) and matched-detection exchange evidence. Those policies were outside this implementation request.

- [before.json](before.json): original audit and source hashes.
- [after.json](after.json): corrected-source audit and hashes; also available as the root `PAPER_VALIDATION_RESULTS.json`.
- `scripts/test_hbgm_fixes.py`: 15 passing regression tests, including 192 seeded matrices checked against an exhaustive oracle and three 200-frame synthetic sequences. Tests cover empty/rectangular matrices, invalid/negative/large costs, no input mutation, timeout boundaries, keyframe expiry, all bank reparenting paths, stitching, and unique nested identities.

```powershell
.\.venv\Scripts\python.exe -B scripts/test_hbgm_fixes.py
.\.venv\Scripts\python.exe -B scripts/validate_paper_modules.py --output PAPER_VALIDATION_RESULTS.json
```

The first command exits 0. The second intentionally exits 1 for the three unresolved scope checks. Runtime: Python 3.12.3, NumPy 2.5.4, SciPy 1.18.1, CPU; separate from the training environment.

## Interpretation and next validation

This establishes the tested structural contracts, not better tracking scores. Fresh child IDs may increase fragmentation; maximum-cardinality assignment may accept additional near-threshold pairs. Detector, direction model, training objectives, thresholds, and historical experiment outputs were preserved.

The updated code can change old experiment predictions. Do not overwrite historical outputs or treat their exact-score assertions as new-code validation. Create a new validation experiment with fixed caches/configuration before claiming a metric improvement. Source data and trained assets are absent in this checkout, so no dataset benchmark was run. Test remains reserved for a separately requested final evaluation.
