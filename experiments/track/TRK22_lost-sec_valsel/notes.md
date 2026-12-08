# TRK22 — `lost_sec` chosen on val, with the step 21 fixes and NMS 0.3 (RESEARCH_LOG step 24, 2026-11-16)

Pre-registered in RESEARCH_LOG step 24 before any result. Val only, no test. Scripted (`run_step24.sh` → `scripts/select_lost_sec.py`),
33 s CPU, exit 0, dataset unchanged. Pipeline fixed: current `hbgm.py` (fixes A + B + C), TRK16 config + step 20 RI, val cache CACHE18
(DET07 at NMS 0.3, adopted this step). Gate passed: `lost_sec` 5 reproduces TRK21 `NEW__nms0.3` (64.4445) exactly.

| lost_sec (s) | 3 | 4 | **5 (paper)** | 6 | **7 (winner)** | 8 | 10 | 12 | 15 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| val mean HOTA | 64.26 | 64.52 | 64.44 | 66.99 | **67.01** | 66.20 | 62.18 | 65.24 | 61.02 | 60.34 |
| VID110 mean | 67.68 | 68.25 | 68.44 | 67.82 | 67.76 | 65.87 | 65.02 | 64.69 | 63.84 | 62.32 |
| VID30 mean | 62.20 | 62.27 | 62.03 | 66.51 | 66.57 | 66.35 | 60.30 | 65.47 | 59.14 | 58.87 |
| #IDs intraop / intracorp / vis | 18/136/276 | 18/113/240 | 18/103/215 | 17/77/195 | 17/76/185 | 17/75/173 | 17/79/160 | 17/75/148 | 17/76/133 | 17/76/122 |

- **Winner (rule): `lost_sec` 7 s, val 67.01** (paper 5 s: 64.44; old code's TRK16 val 66.83). val×25 gives the same score (diff 0.0000).
- **The curve is not smooth, and its shape comes from VID30.**
  - VID110: identity flat from 5 s up (intraop 68.9, intracorp 68.2); only visibility falls as the window grows (68.1 at 5 s → 50.1 at 20 s;
    real out-of-view exits stop ending visibility tracks).
  - VID30: identity jumps between 5 and 6 s (intraop 61.2 → 67.3, intracorp 57.6 → 65.6), stays up for 6–8 s and 12 s, and collapses at 10 s
    and ≥ 15 s (≈ 58 / 57.5). So a few long-gap events in one video decide it: some re-entries need > 5 s; some wrong re-attachments
    happen at 10 s and beyond.
- 6–7 s is a two-point plateau (66.99 / 67.01) with a cliff below (5 s) and a soft decline above (8 s). Evidence for the exact value
  rests on a handful of events in one of the two val videos; disclosed as a transfer risk.
- Deviation from the paper (§4.4, 5 s), disclosed. Test is not scored; the test caches at NMS 0.3 (CACHE19 / CACHE20) are built only for
  the user-requested final evaluation.
