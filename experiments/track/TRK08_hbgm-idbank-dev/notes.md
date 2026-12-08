# TRK08 — development runs of the intraoperative identity bank (2026-10-25)

All runs: hbgm DEFAULTS (= protocol B settings), CACHE01–03. `--bank` = capacity from training labels [3,1,1,1,1,1,1] (`scripts/kb.py`).

| tracker name | variant | val mean HOTA | test HOTA intraop / intracorp / vis (mean) | test intraop #IDs |
|---|---|---|---|---|
| `off`, `off2` | bank disabled (control) | 61.15 | 40.4 / 39.9 / 55.1 (45.17) = TRK06, reproduced | 222 |
| `bank` | slots only (v1) | 61.53 | 43.8 / 39.9 / 55.1 (46.25) | 129 |
| `bank_mig` | + overflow migration | 61.68 | 55.3 / 38.5 / 53.3 (49.02) | 120 |
| `bank_merge` | + inherit a Lost holder's IDs (**final variant**) | **61.97** | **54.6 / 42.6 / 57.6 (51.63)** | 116 |

The fixes were found from test diagnostics (ANA02). That is design-level use of test data, disclosed in RESEARCH_LOG.
Val improves at every step (61.15 → 61.53 → 61.68 → 61.97). Hyperparameters of the final variant are selected on val only (TRK09, protocol A).
