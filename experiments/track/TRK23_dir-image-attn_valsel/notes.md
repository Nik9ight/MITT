# TRK23 — direction estimator with image-dependent Q / V (DIR05) (RESEARCH_LOG step 25, 2026-11-16)

Pre-registered in RESEARCH_LOG step 25 before training. Val only, no test. Launched by the user from their terminal
(`run_step25.sh`, detached): training 19:45–20:03, val cache, both 486 grids in parallel 20:04–20:25; exit 0; dataset unchanged.
`precheck/`: one val run made before launch to confirm the grid's fixed settings reproduce TRK22's 67.0103 (they do, exactly).

## Training (val grasper operator mAP, report only)

| estimator | attention | epochs run | best epoch | val grasper mAP | MSRH AP | centred singular values (val features) |
|---|---|---|---|---|---|---|
| DIR02 | 8 global Q / V vectors | 55 | 35 | **86.9** | 64.8 | 1 · 0.57 · 0.013 · 0.001 · … (≈ 2–3 d) |
| DIR05 | Q, K, V from the image (paper wording) | 23 | **3** | 86.1 | 64.3 | 1 · 0.42 · 0.15 · 0.094 · 0.083 · 0.057 … (high-d) |

DIR05 fits the training set fast (train loss 0.20 at its best epoch, 0.013 at the end) but val mAP peaks at epoch 3; it overfits
much earlier than DIR02. Its features are high-dimensional, as designed.

## Selection (max over the 486 base grid of val mean HOTA; pipeline otherwise fixed at TRK22)

| | val mean | intraop / intracorp / vis | AssA | #IDs | best config |
|---|---|---|---|---|---|
| **C0 DIR02 (CACHE18)** | **67.01** | 67.8 / 67.1 / 66.1 | 69.3 / 67.7 / 66.0 | 17 / 76 / 185 | TRK13 config (w_dir 0.25, match 0.8, rec 1.0, same_dir 0.1, new 0.7, interp 0.8) |
| C1 DIR05 (CACHE21) | 64.82 | 66.9 / 63.2 / 64.3 | 67.5 / 60.3 / 62.6 | 18 / 70 / 156 | w_dir 0.75, match 0.9, rec 0.5, same_dir 0.1, new 0.7, interp 0.8 |

- **Gate passed:** DIR02's grid at the TRK13 config = TRK22's 67.0103 exactly.
- **Rule: DIR02 wins (−2.19 for DIR05) → pipeline stays TRK22.**
- DIR02's grid maximum *is* the pipeline's config, so under the step 21 code, NMS 0.3 and `lost_sec` 7 the TRK13 thresholds are still the
  val optimum (no retune is pending).
- DIR05's best config leans on direction much more (w_dir 0.75, rec_thresh 0.5): its features are used, but association is worse,
  mainly intracorp (AssA 67.7 → 60.3) and visibility. Richer, image-dependent features appear less stable over time than the 2–3-d
  operator/side code, which is what association needs here.
- Caveats: one training run per estimator (seed noise unmeasured); DIR05's epoch-3 optimum suggests it might benefit from more
  regularisation, but trying variants until one wins on two val videos would risk overfitting val.
