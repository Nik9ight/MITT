#!/bin/bash
# TRK22 — lost_sec chosen on val with the step 21 fixes and NMS 0.3 (CACHE18), RESEARCH_LOG step 24 (pre-registered 2026-11-16).
# Val only (no test). CPU only; reads cache CACHE18 (val) and the training labels (kb.py, read-only).
set -e -o pipefail
P=/home/imran/anaconda3/envs/surgitrack/bin/python; W=/home/imran/Desktop/Surgi_Track/work; cd $W
E=TRK22_lost-sec_valsel; D=experiments/track/$E
S=data_prep/verification/snapshots/dataset_before_trk22.tsv
[ -f $S ] || $P scripts/dataset_snapshot.py $S > $D/snapshot_before.log 2>&1
echo "$(date -Is) unit tests" >> $D/status.log
$P -B scripts/test_hbgm_fixes.py > $D/unit_tests.log 2>&1
echo "$(date -Is) val grid start" >> $D/status.log
nice -n 10 $P scripts/select_lost_sec.py --exp $E 2>&1 | grep -v -e "^$" -e "Config:" -e "THRESHOLD" -e "PRINT_CONFIG" -e "^Evaluating" -e "BURST" > $D/select.log
echo "$(date -Is) val grid done" >> $D/status.log
$P scripts/dataset_snapshot.py $D/snapshot_after.tsv > $D/snapshot_after.log 2>&1
$P scripts/dataset_snapshot.py $S $D/snapshot_after.tsv > $D/snapshot_compare.log 2>&1
echo "$(date -Is) exit 0; $(tail -1 $D/snapshot_compare.log)" >> $D/status.log
