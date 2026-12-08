# TRK28 — diagnostic (step 31, report only): B1a–d detectors at their own grid maximum

**Val only, CPU only, no test, no decision.** Pre-registered 2026-11-24 before any result (RESEARCH_LOG step 31).
Run: `run_step31_diag.sh` (26 min wall, 4 grids in parallel); `scripts/diag_det_grid.py`; `summary.json`.
Check: S0 reproduces lost_sec 5/6/7/8 = 64.44 / 66.99 / 67.01 / 66.20 exactly.

## Result: all four get the label "real tracking loss"

S0 = 67.01 (intraop / intracorp / vis HOTA 67.8 / 67.1 / 66.1; intracorp AssA 67.7; VID110 67.8, VID30 66.6; aHOTA 69.63).

| Detector (DIR02, own 486-grid max) | S0 params → grid max | Δ vs S0 | Δ HOTA intraop / intracorp / vis | intracorp AssA | VID110 / VID30 Δ | aHOTA Δ | clean Δ | lost_sec 5 / 6 / 7 / 8 at grid max |
|---|---|---|---|---|---|---|---|---|
| DET10 smoke | 64.36 → 65.04 | −1.97 | −0.46 / −4.24 / −1.23 | 59.5 | −0.28 / −2.99 | +1.38 | −1.81 | 65.51 / 65.12 / 65.04 / 63.94 |
| DET11 specular | 64.25 → 64.31 | −2.70 | −0.88 / −5.57 / −1.64 | 57.9 | +0.19 / −4.45 | +0.44 | −0.04 | 64.63 / 64.19 / 64.31 / 64.27 |
| DET12 blur | 61.50 → 64.33 | −2.68 | −0.99 / −5.98 / −1.06 | 57.1 | −0.45 / −4.05 | +0.26 | −0.73 | 62.97 / 62.42 / 64.33 / 63.84 |
| DET13 fouling | 64.38 → 64.66 | −2.35 | −0.51 / −4.63 / −1.90 | 59.3 | −0.02 / −3.77 | +0.40 | −0.43 | 64.82 / 64.84 / 64.66 / 63.77 |

- Re-tuning recovers little (+0.1 to +0.7; DET12 +2.8, which was mis-tuned at S0's params). VID110 is flat; the loss is all on VID30.
- DetA at grid max is 65.4–66.4 (S0 66.5). The gap is intracorp association (AssA 57–59 vs 67.7), not detection.
- The visual-degradation subset (aHOTA, 185 frames) is slightly higher for all four at grid max. That is B1e's target metric, but B1e's guards (mHOTA not lower, intracorp ≥ −1.0) would be failed by every one of these detectors.

## Caveats (important)

1. **No control.** There is no same-recipe detector without augmentation trained with another seed. So "real tracking loss" is a label under the pre-registered thresholds, not a proof that the augmentation causes it.
2. **S0's numbers are tuned on this val set.** DET07 was itself the best of four detectors on val tracking (TRK13). The 486 grid, `lost_sec` 7 s, NMS 0.3 and the stitching settings were all chosen on val with DET07's detections. S0's lost_sec curve has a VID30 cliff: 64.44 at the paper's 5 s vs 67.01 at 7 s. The retrained detectors show no such cliff: their best across 5–8 s at grid max is 64.3–65.5. So part of the gap may be selection in S0's favour.
3. At matched `lost_sec` 5 s, S0 is 64.44. The grid-max detectors are 65.51 / 64.63 / 62.97 / 64.82, but S0 was not re-gridded at 5 s, so this comparison is not symmetric.
