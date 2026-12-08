# TRK26 — plan C2: long-term memory gallery for re-entry (RESEARCH_LOG step 29)

**Val only, no test.** Pre-registered 2026-11-23, before any result.
- Runner: `plan_phaseA.py --only C2 --exp TRK26_planC2_gallery_valsel`; code: `hbgm.py gal_k / gal_sim`.
- Gate: S0 reproduced 67.0103 exactly. Unit tests 15/15. No dataset reads (cache only).

## Result: NEUTRAL (intraop IDSW −0.9% < the 5% bar); not stacked, SA = S0

| Config | Intraop IDSW | Val mHOTA | Δ per video (VID110 / VID30) |
|---|---|---|---|
| parent S0 | 114 | 67.010 | — |
| all six (K 5/10/20 × max/top-3) | 113 | 67.160 | +0.01 / +0.23 |
| *diagnostic, not in the grid:* operator gate only (`gal_k` 0 = empty gallery, EMA feature) | **111** | **67.162** | |

Secondary numbers:
- Online line (S0_on): 64.732 → 65.046, IDSW 121 → 118.
- Val×25 of the winner: 67.246 (1 fps 67.160).

## Reading

- **The gallery has no effect.** All six K / similarity variants are identical. Swapping the EMA feature for the best-of-K gallery never changes a recovery assignment. This fits TRK21's finding that DIR02's direction features are effectively 3-dimensional, so the gallery holds nearly the same vector K times. `rec_thresh` 1.0 also admits every same-class pair.
- **The whole gain comes from the operator gate in recovery.** Without the gallery it scores slightly *better* (67.162, IDSW 111, −2.6%). That is still below the IDSW bar and the +0.5 rule.
- **Candidate for the FINAL revisit of neutral components (plan v2 §13.1):** the recovery operator gate (+0.15) together with A5b (+0.04).
