# TRK16 — S4 operator-keyed grasper identity (RESEARCH_LOG step 17, 2026-11-03)

Pre-registered in RESEARCH_LOG step 17 before any result. Fully scripted (`run_step17.sh`): 7-config val grid → val winner →
test once. Ran 21:44–21:45 (CPU, nice 10); exit 0; dataset unchanged (`snapshot_compare.log`).

- Base fixed: TRK15 winner = TRK13 config + identity bank + S1 (3 s, same class) + S2 (30 s). Regression check: S4 off =
  TRK15 val 66.6429 exactly.
- S4 (`stitch.py st_op`): grasper units take the intraop label of their consensus operator (MSLH / ASRH / MSRH, from the
  direction estimator's `op_prob`) if the operator margin ≥ `st_op`. Basis: in every training and val video, grasper intraop
  IDs map 1:1 to operators.

## Val (selection)

| config | val mean | intraop | intracorp | vis | #IDs |
|---|---|---|---|---|---|
| S4 off (= TRK15) | 66.64 | 67.2 | 66.2 | 66.5 | 19 / 75 / 204 |
| **st_op 0.2, unit vis (winner)** | **66.83** | **67.8** | 66.2 | 66.5 | 19 / 82 / 204 |
| st_op 0.2, unit icorp | 66.67 | 67.3 | 66.2 | 66.5 | 19 / 75 / 204 |
| st_op 0.5, vis / icorp | 66.81 / 66.64 | 67.7 / 67.2 | | | |
| st_op 0.8, vis / icorp | 66.77 / 66.64 | 67.6 / 67.2 | | | |

- Every visibility-unit setting helps intraop on val (+0.4 to +0.6). The intracorp-unit settings barely move (pred intracorp segments
  are coarser and mix tools more often).
- Val grasper GT boxes on a non-dominant intraop ID: 150 (5.2%) → 85 (3.0%).
- The val margin is small (+0.19 mean), as the pre-registration expected (small headroom).

## Test (scored once): `s_st_op0.2_st_op_unitvis`

| test | HOTA | DetA | AssA | IDF1 | IDSW | #IDs (GT) |
|---|---|---|---|---|---|---|
| intraoperative | **58.5** (TRK15 57.0) | 67.9 | 50.4 (48.0) | 72.1 (69.1) | 854 | 100 (70) |
| intracorporeal | 48.8 (49.0) | 67.9 | 35.0 (35.4) | 52.1 (52.2) | 926 (848) | 579 (247; TRK15 446) |
| visibility | 61.0 (61.0) | 67.9 | 54.9 | 70.8 | 714 | 1117 (916) |

Mean 56.06 vs TRK15 55.67 (+0.39). Paper FSL 67.3 / 55.2 / 61.6 → 87% / 88% / 99%.

- The intraop gain transferred (+1.5), larger than on val, even though test MSRH operator AP is known to be low (rare class).
- Intracorp −0.2 on test: the designed split ("a visibility track that leaves part of its intracorp segment behind gets a
  new intracorp ID") added intracorp IDs (446 → 579). On val that split was neutral (66.24 vs 66.25). Reported as is: the
  config was fixed on val.
- Intraop ID count did not fall (99 → 100): S4 corrects which grasper identity a track carries; it does not remove the
  extra intraop IDs at 25 fps.
