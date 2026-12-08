# TRK14 — frame-rate study of the headline model (run 2026-11-01, 38 s, CPU at nice 10; dataset unchanged)

Same model and same val-selected config as TRK13 (DET07 + DIR02 + HBGM + bank; w_dir 0.25, match 0.8, rec 1.0, same_dir 0.1,
new 0.7, interp 0.8 s) at every rate. The tracker sees every 25th / 5th / every frame. All 15282 annotated frames are scored at every rate.

| tracker rate | intraop HOTA / DetA / AssA | intracorp | visibility | mean | #IDs intraop / intracorp / vis (GT 70 / 247 / 916) | IDSW intraop |
|---|---|---|---|---|---|---|
| 1 fps | 58.4 / 67.7 / 50.5 | **50.8** / 67.7 / 38.1 | 60.1 / 67.7 / 53.6 | **56.44** | **74** / 312 / **906** | 854 |
| 5 fps | **59.3** / 67.7 / 52.0 | 49.5 / 67.7 / 36.2 | **60.2** / 67.8 / 53.5 | 56.31 | 84 / 460 / 1050 | 767 |
| 25 fps (= TRK13, reproduced exactly) | 57.1 / 67.9 / 48.0 | 46.0 / 68.0 / 31.2 | 59.6 / 68.0 / 52.5 | 54.24 | 98 / 715 / 1266 | 861 |

**Reading:** the same model scores *higher* when the tracker sees fewer frames, mostly through association: intracorporeal AssA 31.2 → 38.1
and ID counts at 1 fps ≈ GT (74 vs 70; 906 vs 916). DetA is ~flat. The 25 fps ID inflation is therefore a **behaviour of the tracker at
high frame rate** (more frames give more chances to fragment), not a weakness of the detector or the direction features. A
plausible cause is that every hyperparameter was selected on val, which only exists at 1 fps. The config fits 1 fps behaviour, and
converting time constants to seconds does not make it frame-rate invariant.
**Per the pre-registered rule (step 15) the headline stays at 25 fps (57.1 / 46.0 / 59.6).** Choosing the operating rate by these test
scores would be leakage. These are analysis results (the paper's Fig. 4 analogue).
