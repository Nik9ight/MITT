# TRK24 — EXPERIMENT_PLAN v2 Phase A: association-only components (RESEARCH_LOG step 27)

**Val only, no test.** Pre-registered 2026-11-23, before any result (RESEARCH_LOG step 27). Run: `scripts/plan_phaseA.py`
(5.5 min, CPU); log `phaseA.log` / `run.out`; everything else in `summary.json` and `../../plan_registry.jsonl`.

- Parent: S0 = TRK22 `pipeline_params` on CACHE18. Gate: 67.0103, the TRK22 `winner_val`, reproduced exactly.
- With every new switch off, the modified `hbgm.py` reproduces S0 bit-for-bit, on val and on val×25. The 15 unit tests pass.
- Dataset unchanged: the before/after snapshot compare prints `DATASET UNCHANGED`. The CMC pass read the val PNGs.

## Result: all four rejected; SA = S0 (the pipeline is unchanged)

| Exp | Component | Target (parent → sweep winner) | Winner | Δ val mHOTA | Decision |
|---|---|---|---|---|---|
| A1 | CMC (sparse τ 0.3 / 0.5, ECC) | AssA vis+intraop 67.63 → 67.54 | sparse τ 0.3 | −0.35 (all 3 configs lower) | **reject**: no config passes the mHOTA guard |
| A2 | BYTE thresholds + operator veto | DetA smoke∪refl∪blur 71.22 → 71.22 | τ_h 0.5, τ_l 0.1 (= S0 + veto) | +0.001 | **reject**: no target gain |
| A3 | confidence-gated embedding update | intraop IDSW 114 → 114 | α_f 0.9, σ 0.4 | −0.76 (intracorp −2.3) | **reject**: guards fail, IDSW not reduced |
| A4 | SSC / operator slots | — | — | — | **n/a**: already in S0 (identity bank + S4) |
| A5a | GSI (G 0.4 / 1 / 2 s) | AssA intracorp+intraop 68.52 → 68.52 | G 0.4 s (fills nothing at 1 fps) | +0.000 | **reject**: no target gain; G 1 / 2 s: −0.85 / −1.56, clean −2.0 / −3.5 |

Per config (val mHOTA, S0 = 67.010):

| A1 | sparse τ0.3 66.663 · sparse τ0.5 66.957 · ECC 66.198 |
|---|---|
| A2 (τ_h, τ_l) | (0.5, 0.1) 67.012 · (0.5, 0.2) 66.980 · (0.5, 0.3) 66.877 · (0.6, 0.1) 66.458 · (0.6, 0.2) 66.410 · (0.6, 0.3) 66.304 |
| A3 (α_f, σ) | (0.9, 0.4) 66.250 · (0.9, 0.6) 66.265 · (0.95, 0.4) 66.212 · (0.95, 0.6) 66.031 |
| A5a G | 0.4 s 67.010 · 1 s 66.162 · 2 s 65.452 |

Secondary numbers:
- **Online line** (S0_on = no stitching or interpolation, val 64.732): A1 64.349, A2 64.735, A3 64.520. Nothing helps there either.
- **Val×25** of the online winners: A1 66.663 and A2 67.012 (both equal to their 1 fps scores); A3 66.215 (1 fps 66.250).
- **Visual subset** (aHOTA, 185 frames), parent 69.63: A1 69.15, A2 69.63, A3 69.27, A5a 69.63. Smoke (145 frames), parent 73.87: A1 73.37, A2 73.87, A3 73.45.

## Reading

- **A1.** The warps are oriented correctly. On 150 random frame pairs per video, the median absolute photometric error of the warped frame t−1 vs frame t was:
  - VID110: identity 11.9, sparse 12.6, inverse-sparse 15.8, ECC 11.3;
  - VID30: identity 25.6, sparse 23.6, inverse-sparse 33.3, ECC 23.7.

  ECC beats identity on 86–89% of the pairs, yet ECC hurts tracking the most. Aligning the *tissue* does not align the *tools*: at 1 fps they pivot about the trocar and move relative to the background. So background CMC moves the stored tool boxes away from where the tools are. The 25 fps effect is unmeasured; it would need 25 fps non-test video.
- **A2.** At S0's thresholds the operator veto changes nothing (+0.001). Raising τ_h to 0.6 costs 0.5–0.7 mHOTA. Raising τ_l to 0.2/0.3 slightly hurts identity, with no DetA gain on smoke. S0's BYTE thresholds (never tuned before) sit at the val optimum of this grid.
- **A3.** Gating out low-confidence and overlapping detections freezes features while the tool turns. Intracorp association suffers most (−2.1 to −2.6). Intraop IDSW does not fall.
- **A5a.** At 1 fps, GSI's length scale (StrongSORT's τ = 10, in 25 fps-equivalent frames) is below one frame for every track longer than 40 s, so the smoothing is the identity. Only the gap fill acts, and filling 1–2 s gaps at 1 fps adds wrong boxes (clean −2 to −3.5). GSI's 25 fps behaviour is unmeasured.

Not run: A5b AFLink (next in the queue), and the 25 fps test CMC cache (A1 was not accepted).
