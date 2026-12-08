# TRK10 — bank-guided track birth, development on VAL only (2026-10-25)

Idea (ANA03, option a): a leftover detection with birth_conf ≤ conf < new_thresh may revive a free intraop slot whose
direction matches (cos-dist < rec_thresh). The inactive holder is re-activated, or a track starts on the slot. `hbgm.py birth_conf`, off by default.
All runs: TRK09 config A (w_dir 0.5, match 0.6, rec 0.5, same_dir 0.1, new 0.7, interp 0.8) + bank. **Val only; test not run.**

| birth_conf | output boxes | intraop HOTA / DetA / AssA | intracorp | visibility | mean |
|---|---|---|---|---|---|
| off (= TRK09-A, reproduced) | 6565 | 66.7 / 65.4 / 68.1 | 60.2 / 65.4 / 55.5 | 64.1 / 65.4 / 63.0 | **63.68** |
| 0.1 | 7349 | 61.3 / 63.5 / 59.1 | 54.6 / 63.5 / 47.1 | 62.9 / 63.5 / 62.5 | 59.61 |
| 0.2 | 7182 | 62.9 / 64.3 / 61.6 | 55.5 / 64.3 / 48.0 | 62.9 / 64.4 / 61.7 | 60.46 |
| 0.3 | 7054 | 62.9 / 65.1 / 60.9 | 55.7 / 65.1 / 47.8 | 63.6 / 65.1 / 62.2 | 60.74 |
| 0.4 | 6951 | 65.3 / 65.4 / 65.2 | 56.8 / 65.5 / 49.4 | 63.9 / 65.5 / 62.6 | 62.01 |
| 0.5 | 6799 | 66.7 / 65.5 / 68.0 | 57.7 / 65.5 / 50.9 | 64.0 / 65.5 / 62.8 | 62.83 |
| 0.6 | 6707 | 66.8 / 65.6 / 68.1 | 57.3 / 65.6 / 50.1 | 64.1 / 65.6 / 62.9 | 62.76 |

**Verdict: rejected on val.** The extra boxes do not raise DetA, so low-conf detections are often badly localized or false. Each
revival also opens new visibility/intracorporeal segments, which costs intracorporeal AssA. birth_conf stays off.
