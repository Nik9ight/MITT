#!/bin/bash
# TRK20 — step 21's HBGM fixes (commit deab695) measured on val, RESEARCH_LOG step 22 (pre-registered 2026-11-15).
# Fully scripted, val only (no test). CPU only; reads cache CACHE09 (val) and the training labels (kb.py, read-only).
set -e
P=/home/imran/anaconda3/envs/surgitrack/bin/python; W=/home/imran/Desktop/Surgi_Track/work; cd $W
E=TRK20_hbgm-fixes_valcheck; D=experiments/track/$E
S=data_prep/verification/snapshots/dataset_before_trk20.tsv
$P scripts/dataset_snapshot.py $S > $D/snapshot_before.log 2>&1
echo "$(date -Is) unit tests + audit" >> $D/status.log
$P -B scripts/test_hbgm_fixes.py > $D/unit_tests.log 2>&1
$P -B scripts/validate_paper_modules.py --output $D/paper_modules_audit.json > $D/paper_modules_audit.log 2>&1 || true  # exits 1 by design (3 open checks)
echo "$(date -Is) val runs start" >> $D/status.log
nice -n 10 $P scripts/verify_fixes.py --exp $E 2>&1 | grep -v -e "^$" -e "Config:" -e "THRESHOLD" -e "PRINT_CONFIG" -e "^Evaluating" -e "BURST" > $D/verify_fixes.log
echo "$(date -Is) val runs done" >> $D/status.log
$P scripts/dataset_snapshot.py $D/snapshot_after.tsv > $D/snapshot_after.log 2>&1
$P scripts/dataset_snapshot.py $S $D/snapshot_after.tsv > $D/snapshot_compare.log 2>&1
echo "$(date -Is) exit 0; $(tail -1 $D/snapshot_compare.log)" >> $D/status.log
