# TRK19 — frame-rate-invariant HBGM (RESEARCH_LOG step 20, 2026-11-08)

Pre-registered in RESEARCH_LOG step 20 before any result. Val only, no test run. Scripted (`run_step20.sh` → `scripts/rate_check.py`),
33 s CPU (nice 10), exit 0, dataset unchanged (`snapshot_compare.log`).

**Candidate RI** = TRK16's full config (TRK13 tracker config + bank + S1 3 s + S2 30 s + S4 0.2 vis) + `kf_sec` 1.0 + `ema_sec` True
(`scripts/hbgm.py`):
- `kf_sec`: identity decisions (tentative confirmation/removal, Eq. 11 OOB, recovery, births + bank slot choice, overflow migration,
  class-consensus switch) only on keyframes t ≡ 0 (mod round(kf_sec × fps)). Association, Lost/OOCV, EMA updates and outputs run every frame.
- `ema_sec`: the EMA factor is per second (ema^(1/fps) per matched frame).
- Both are exact no-ops at 1 fps.

## Checks (val)

| run | tracker fps | val mean | intraop / intracorp / vis | intracorp AssA | #IDs (intraop / intracorp / vis) |
|---|---|---|---|---|---|
| TRK16 tracker, re-run | 1 | 66.8286 | 67.8 / 66.2 / 66.5 | 66.2 | 19 / 82 / 204 |
| **RI** | 1 | **66.8286** | 67.8 / 66.2 / 66.5 | 66.2 | 19 / 82 / 204 |
| **RI on val×25** | 25 | **66.8286** (+4e-6) | 67.8 / 66.2 / 66.5 | 66.2 | 19 / 83 / 204 |
| *report only:* TRK16 tracker on val×25 | 25 | 62.63 | 65.2 / 56.9 / 65.8 | 49.1 | 19 / 129 / 217 |
| *report only:* `kf_sec` alone on val×25 | 25 | 63.40 | 65.3 / 59.0 / 65.9 | 52.5 | 19 / 119 / 213 |
| *report only:* `ema_sec` alone on val×25 | 25 | 64.87 | 64.3 / 64.0 / 66.3 | 62.1 | 19 / 95 / 211 |

- **C1 PASS:** the re-run TRK16 tracker and RI both give 66.82862570443979 (= TRK16's val), and their MOT files are byte-identical.
- **C2 PASS:** RI on val×25 is within 4e-6 of its 1 fps score (tolerance 0.5). One extra intracorp ID (82 → 83), from the EMA path
  (25 renormalised small steps vs one step).
- **Adopted** (pre-registered rule): RI is the pipeline's tracker for the next final evaluation (`summary.json`: `base_params` + `candidate`).

**What val×25 shows (report only, idealised):** each val frame repeated 25 times has no motion and no detector flicker, yet the
frame-counted TRK16 tracker loses 4.2 mean HOTA (intracorp 66.2 → 56.9, intracorp IDs 82 → 129) just from being run at 25 fps.
Each switch alone recovers part of it; together they recover all of it. This is a val-only demonstration that the old tracker's
behaviour depends on the frame rate. It is **not** an estimate of the real 25 fps gain: real video adds motion and flicker.

No test run. Per the pre-registration, when the user asks for the final evaluation the pipeline with RI is scored on test once and is
the headline whatever its score (no TRK16-vs-RI comparison on test).
