# TRK15 — class consensus + offline tracklet stitching (RESEARCH_LOG step 16, 2026-11-03)

Pre-registered in RESEARCH_LOG step 16 before any result. Fully scripted (`run_step16.sh`): val grid → val winner → test once.
Ran 21:22–21:31 (CPU, nice 10); exit 0; dataset unchanged (`snapshot_compare.log`).

- Base: TRK13 val-selected tracker config (w_dir 0.25, match 0.8, rec 1.0, same_dir 0.1, new 0.7, interp 0.8 s) + identity
  bank; DET07 / DIR02 caches (CACHE09 val, CACHE12/13 test). Not re-tuned.
- Grid (224 on val): `cls_pen` {off, 0.1, 0.2, 0.3} × S1 `st_gap` {off, 1, 2, 3 s} × `st_cls` {T, F} × S3 `st_iop` {off, on} ×
  S2 `st_icorp` {off, 10, 30, 60 s}. Regression check: all-off = TRK13 val 64.7213 exactly.

## Val (selection)

| config | val mean | intraop | intracorp | vis | #IDs (GT 18 / 50 / 211) |
|---|---|---|---|---|---|
| all off (= TRK13) | 64.72 | 67.2 | 60.7 | 66.3 | 19 / 89 / 212 |
| class consensus only (cls_pen 0.1) | 65.28 | | | | |
| S1 only (3 s, same class) | 65.94 | | | | |
| S3 only | 64.72 (no effect: val already at capacity) | | | | |
| S2 only (30 s) | 66.37 | 67.2 | 65.7 | 66.3 | 19 / 79 / 212 |
| **winner: S1 3 s same class + S2 30 s** | **66.64** | 67.2 | **66.2** | 66.5 | 19 / 75 / 204 |

- Tie: S3 on/off are exactly equal (66.6429) → off (earlier in grid order). S2 60 s: 66.6400.
- Class consensus helps alone (+0.56), but hurts on top of stitching (best with cls_pen: 66.30 / 66.19 / 66.08 for
  0.1 / 0.2 / 0.3). Stitching repairs the same class-flip fragments offline, and the penalty then only adds cross-class
  mistakes. **Not adopted.**
- S1 with `st_cls=False` (no class check) is always worse than with it.

## Test (scored once): winner `s_cls_penNone_st_gap3.0_st_clsTrue_st_iopFalse_st_icorp30.0`

| test | HOTA | DetA | AssA | IDF1 | IDSW | #IDs (GT) |
|---|---|---|---|---|---|---|
| intraoperative | 57.0 (TRK13 57.1) | 67.9 | 48.0 | 69.1 | 855 (861) | 99 (70) |
| intracorporeal | **49.0** (46.0) | 68.0 | 35.4 (31.2) | 52.2 (47.4) | 848 (976) | 446 (247; TRK13 715) |
| visibility | **61.0** (59.6) | 67.9 | 54.9 (52.5) | 70.8 (68.5) | 714 (807) | 1117 (916; TRK13 1266) |

Mean 55.67 vs TRK13 54.24 (+1.43). Paper FSL 67.3 / 55.2 / 61.6 → 85% / 89% / 99%.

## Val diagnosis of the winner (pre-registered)

Same per-frame matching as the design diagnosis (IoU ≥ 0.5):
- **Intracorp fragmentation:** 23 → 10.
- **Visibility fragmentation:** 35 → 22.
- **Real exits:** still detected, 26 / 30.
- **Switches:** a GT tool's box briefly carried by another live track. Unchanged at 80 distinct pairs, and now the dominant identity
  error; most are grasper ↔ grasper. Neither component targets them.
