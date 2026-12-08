# TRK12 — cost-ensemble modes (paper Table 5), development on VAL only (2026-10-26)

`hbgm.py ensemble` (design in its docstring and RESEARCH_LOG step 13). Three voters: overlap, direction (< rec_thresh), centre distance (< 0.15 of the diagonal).
Each votes via its own one-to-one assignment, with weights from w_dir. "vote" = weighted majority; "wav" = (1−λ)·wavg + λ·(1 − vote share).
All runs: TRK09 config A + bank. **Val only; test not run.**

| mode | intraop HOTA / DetA / AssA | intracorp | visibility | mean | #IDs intraop / intracorp / vis (GT 18 / 37 / 127) |
|---|---|---|---|---|---|
| wavg (= TRK09-A, reproduced) | 66.7 / 65.4 / 68.1 | 60.2 / 65.4 / 55.5 | 64.1 / 65.4 / 63.0 | 63.68 | 18 / 94 / 219 |
| vote | 66.8 / 65.4 / 68.2 | 60.3 / 65.4 / 55.6 | 63.0 / 65.4 / 60.8 | 63.35 | 17 / 89 / 206 |
| wav λ=0.25 | 66.8 / 65.4 / 68.2 | 60.3 / 65.4 / 55.6 | 64.1 / 65.4 / 63.0 | 63.74 | 18 / 92 / 216 |
| wav λ=0.5 | 66.8 / 65.4 / 68.2 | 60.3 / 65.4 / 55.6 | 63.0 / 65.4 / 60.8 | 63.34 | 18 / 91 / 211 |
| wav λ=0.75 | 66.8 / 65.4 / 68.2 | 60.3 / 65.4 / 55.6 | 63.0 / 65.4 / 60.8 | 63.35 | 17 / 89 / 206 |

**Reading:** all modes are within 0.4 mean HOTA on val. Val association at 1 fps is already at its ceiling (18/18 intraop IDs),
so val cannot discriminate association mechanisms. Their effect, if any, is in the 25 fps failure (test: 101 vs 70 intraop IDs),
which val cannot show. That is the same methodological limit as ANA03.
