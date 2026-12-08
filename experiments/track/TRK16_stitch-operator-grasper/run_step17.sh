#!/bin/bash
# TRK16 — S4 operator-keyed grasper identity, RESEARCH_LOG step 17 (pre-registered 2026-11-03).
# Fully scripted, no manual choice between stages: val grid (7 configs on the fixed TRK15 winner) -> val winner
# -> test ONCE (skipped if all-off wins). CPU only; reads caches CACHE09/12/13 and the training labels (kb.py, read-only).
set -e
P=/home/imran/anaconda3/envs/surgitrack/bin/python; W=/home/imran/Desktop/Surgi_Track/work; cd $W
E=TRK16_stitch-operator-grasper; D=experiments/track/$E
S=data_prep/verification/snapshots/dataset_before_trk16.tsv
$P scripts/dataset_snapshot.py $S > $D/snapshot_before.log 2>&1
echo "$(date -Is) val grid start" >> $D/status.log
nice -n 10 $P scripts/grid_stitch.py --grid step17 --exp $E --split val > $D/grid_val.log 2>&1
echo "$(date -Is) val grid done; selection + test" >> $D/status.log
nice -n 10 $P scripts/grid_stitch.py --grid step17 --exp $E --final > $D/final.log 2>&1
echo "$(date -Is) final done" >> $D/status.log
$P scripts/dataset_snapshot.py $D/snapshot_after.tsv > $D/snapshot_after.log 2>&1
$P scripts/dataset_snapshot.py $S $D/snapshot_after.tsv > $D/snapshot_compare.log 2>&1
echo "$(date -Is) exit 0; $(tail -1 $D/snapshot_compare.log)" >> $D/status.log
