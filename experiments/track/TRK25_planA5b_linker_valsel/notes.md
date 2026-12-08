# TRK25 — plan A5b: learned appearance-free linker for intracorp gaps > 30 s (RESEARCH_LOG step 28)

**Val only, no test.** Pre-registered 2026-11-23, after step 27's result and before this one.
- Linker: `scripts/linker.py` → `linker.json`; training log in `linker_train.log`.
- Stitching step S5 (`stitch.py st_link`); runner `plan_phaseA.py --only A5b --exp TRK25_planA5b_linker_valsel`.
- Gate: S0 reproduced 67.0103 exactly. Unit tests 15/15. Dataset unchanged (the linker reads the train label JSONs).

## Linker (train GT only)
- Training pairs: 193 junctions, 115 same intracorp / 78 different. These are consecutive visibility tracks inside one intraop ID, with gap > 30 s.
- Leave-one-video-out on train:

  | C | log loss | AUC | accuracy |
  |---|---|---|---|
  | 0.01 | 0.430 | 0.918 | 0.860 |
  | **0.1 (chosen)** | **0.351** | **0.917** | **0.886** |
  | 1 | 0.444 | 0.894 | 0.829 |
  | 10 | 0.631 | 0.870 | 0.819 |

  The base-rate log loss is 0.675.
- Largest standardised coefficients: log gap −0.67, grasper +0.46, exit at the right border −0.37, specimen bag +0.36, hook −0.35.

## Result: NEUTRAL (target +0.13 < 0.5); not stacked, SA = S0

| Config | Target: AssA (intracorp + intraop) / 2 | Val mHOTA | Intracorp IDs (GT 50) | Δ per video (VID110 / VID30) |
|---|---|---|---|---|
| parent S0 | 68.521 | 67.010 | 76 | — |
| `st_link` 0.5 | 68.648 | 67.052 | 71 | −0.01 / +0.07 |
| **`st_link` 0.7 (winner)** | **68.650** | **67.052** | 72 | −0.01 / +0.07 |
| `st_link` 0.9 | 68.520 | 67.010 | 75 | 0.00 / 0.00 |

**Why the gain is small (val-only diagnostic).**
- On S0's val output, 47 long-gap junctions pass the operator gate (15 in VID110, 32 in VID30). Only 6 of them score ≥ 0.5, 5 score ≥ 0.7, and 1 scores ≥ 0.9.
- The val GT split for such junctions is balanced (32 same / 31 different), so the linker is far too conservative on *predicted* segment ends.
- A model fitted on clean GT junctions does not transfer to the tracker's junctions. Those end at detection dropouts as well as true exits, with noisier boxes.
- Recalibrating the linker on predicted junctions would be a new, separately pre-registered step. With train detections in-sample for the detector, it would also need care.
