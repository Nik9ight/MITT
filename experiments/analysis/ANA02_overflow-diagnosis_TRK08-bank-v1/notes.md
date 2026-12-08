# ANA02 — where intraop IDs leak in the first identity-bank version (TRK08 `bank`), test, 2026-10-25

Bank v1 (slots, no migration, no merge), hbgm DEFAULTS: test intraop HOTA 43.8, 129 intraop IDs (8 videos × capacity 9 = 72).
GT boxes per GT class, by where they landed (matched on annotated frames, IoU ≥ 0.5):

| GT class | GT IDs | boxes | on dominant pred ID | other pred IDs | unmatched | on an **overflow** ID | pred ID of another class |
|---|---|---|---|---|---|---|---|
| grasper | 23 | 16424 | 41.0% | 46.3% | 12.8% | 22.7% | 1.0% |
| bipolar | 8 | 1232 | 54.7% | 34.6% | 10.7% | 45.5% | 5.5% |
| hook | 8 | 9144 | 58.2% | 37.2% | 4.6% | **50.5%** | 0.3% |
| scissors | 8 | 208 | 68.8% | 25.5% | 5.8% | 14.8% | 22.4% |
| clipper | 8 | 585 | 70.6% | 19.1% | 10.3% | 14.7% | 8.4% |
| irrigator | 7 | 674 | 27.3% | 15.9% | 56.8% | 31.6% | 10.7% |
| specimen bag | 8 | 1727 | 29.8% | 29.5% | 40.6% | 44.4% | 6.3% |

Diagnosis: a second live track of a single-instance class gets an overflow slot and keeps it for life, so overflow IDs carry
long stretches of the tool. Fixes in TRK08: overflow migration (`bank_mig`), then inheriting a Lost holder's IDs (`bank_merge`).
NOTE: this diagnosis used test outputs. Each fix was also checked to improve val (see TRK08 notes).
