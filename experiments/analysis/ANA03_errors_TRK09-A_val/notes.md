# ANA03 — TRK09 config A (HBGM + identity bank) diagnosed on VAL (1 fps), 2026-10-25

`scripts/analyze_errors.py --config A --grid TRK09_hbgm-idbank-grid-protocols-A-D --split val --out ANA03_errors_TRK09-A_val`
(reproduces the grid run: 6565 output boxes). Full output: `errors_A.json`.

**Intraop association on val is essentially solved:**
- 18 predicted intraop IDs for 18 GT IDs; no overflow IDs.
- Continuity 98.9%; re-entries recovered 89.2% (65 events).
- GT boxes on a wrong predicted ID: **1.4%**. Dominant ID 80.8%; **unmatched 17.8%**.

Per GT class, unmatched share: grasper 15.6%, bipolar 5.6%, hook 5.8%, scissors 32.7%, clipper 18.4%, **irrigator 71.8%**, **specimen bag 41.5%**.

**Why the 1351 unmatched GT boxes (val) have no output:**

| cause | n | share |
|---|---|---|
| detector miss (no detection with IoU ≥ 0.5) | 470 | 34.8% |
| detected only below conf 0.1 | 249 | 18.4% |
| detected at conf 0.1–0.5 (can only *continue* a track, never start one) | 482 | 35.7% |
| detected at conf 0.5–0.7 (≥ t_high, < new_thresh 0.7) | 118 | 8.7% |
| detected at conf ≥ 0.7 but not output | 32 | 2.4% |

Irrigator: 117 low-conf, 91 missed, 55 < 0.1, 34 mid-conf. Specimen bag: 122 low-conf, 84 < 0.1, 64 missed, 27 mid-conf.

**Readings:**
1. Val at 1 fps cannot reproduce test's remaining failure (intraop ID inflation, 101 vs 70 at 25 fps). There is no val video, so
   25 fps behaviour can only be studied on test.
2. On val the remaining loss is coverage. ~53% is the detector (missed / < 0.1). ~44% is detections at 0.1–0.7 that the tracker
   cannot start a track from. The grid preferred the strictest new_thresh (0.7), so lowering the global threshold is not the
   answer. A bank-guided track birth (start a track from a low-conf detection only if its class slot is free and its direction
   matches that slot) is a val-testable idea.
