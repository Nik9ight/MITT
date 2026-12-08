# TRK21 — verification of the remaining `PAPER_VALIDATION.md` findings (RESEARCH_LOG step 23, 2026-11-16)

Pre-registered in RESEARCH_LOG step 23 before any result. Val only, report only, no test. Scripted (`run_step23.sh` →
`cache_val.py --iou 0.3` + `scripts/verify_findings.py`); exit 0; dataset unchanged (`snapshot_compare.log`).
Attempt 1 stopped on a SyntaxError in `verify_findings.py` after the NMS 0.3 cache was built and before any tracking; fixed and resumed
(the cache was kept; `status.log`).
Fixed config: TRK16 + step 20 RI. Bases: **NEW** (repo code with step 21 fixes A+B+C) and **NEW − B** (fix B reverted).

## Finding 1 — direction features (DIR02, val, 11 340 detections, raw fp16, CACHE09)

| | σ₁ … σ₈ relative to σ₁ |
|---|---|
| raw | 1 · 0.621 · 0.413 · 0.0095 · 0.0011 · 0.00025 · 0.00015 · 0.00008 |
| centred | 1 · 0.629 · 0.0138 · 0.0011 · 0.00026 · 0.00016 · 0.00008 · 0.00003 |

Confirmed, and stronger than the audit's bound: by construction the 256-d feature lies in the span of 8 learned vectors (affine dim ≤ 7).
The trained DIR02 features are **effectively 3-dimensional** (2 after centring); everything past the 3rd singular value is < 1% of σ₁.

## Findings 5a / 5b and the paper's NMS (val mean HOTA; Δ vs switches off)

| variant | NEW | Δ | NEW − B | Δ | recommended (both Δ > 0) |
|---|---|---|---|---|---|
| off (gates: = TRK20 exactly) | 64.30 | — | 66.84 | — | — |
| 5a `rec_lost` (Lost in direction-only recovery) | 61.89 | −2.41 | 65.21 | −1.63 | no |
| 5b `eq11_all` (Eq. 11 over matched detections too) | 64.25 | −0.05 | 66.33 | −0.51 | no |
| 5a + 5b | 61.82 | −2.47 | 64.58 | −2.26 | no |
| NMS 0.3 (CACHE18; paper §4.2) | 64.44 | +0.15 | 66.99 | +0.15 | **yes** |

- **5a:** the restriction is real (recovery pool = OOCV + OOB), and widening it hurts on val. With `rec_thresh` 1.0 (tuned with Lost
  excluded), direction-only recovery accepts almost any same-class detection, so Lost tracks are re-attached to the wrong tools
  (intraop AssA 61.9 → 54.7 on NEW).
- **5b:** the restriction is real; widening it is neutral to slightly negative (more OOB marks → more intracorp IDs, 109 → 123 on NEW).
- **NMS 0.3:** small, consistent gain on both bases (+0.15): fewer duplicate boxes (#dets 6780 → 6744), fewer IDs (intraop 20 → 18 on NEW;
  val GT has 18). Adopting it needs a new test detection cache at NMS 0.3 (505k frames) at final evaluation.
- Fixed-config results: each variant might do differently after retuning thresholds; not measured here.
