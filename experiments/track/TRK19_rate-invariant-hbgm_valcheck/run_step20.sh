#!/bin/bash
# TRK19 — frame-rate-invariant HBGM (hbgm.py kf_sec + ema_sec), RESEARCH_LOG step 20 (pre-registered 2026-11-08).
# Fully scripted, val only (no test): C1 1 fps regression, C2 val x25 frame-repetition check, report-only x25 runs -> summary.json.
# CPU only; reads caches CACHE09 (val) and the training labels (kb.py, read-only).
set -e
P=/home/imran/anaconda3/envs/surgitrack/bin/python; W=/home/imran/Desktop/Surgi_Track/work; cd $W
E=TRK19_rate-invariant-hbgm_valcheck; D=experiments/track/$E
S=data_prep/verification/snapshots/dataset_before_trk19.tsv
$P scripts/dataset_snapshot.py $S > $D/snapshot_before.log 2>&1
echo "$(date -Is) val checks start" >> $D/status.log
nice -n 10 $P scripts/rate_check.py --exp $E > $D/rate_check.log 2>&1
echo "$(date -Is) val checks done" >> $D/status.log
$P scripts/dataset_snapshot.py $D/snapshot_after.tsv > $D/snapshot_after.log 2>&1
$P scripts/dataset_snapshot.py $S $D/snapshot_after.tsv > $D/snapshot_compare.log 2>&1
echo "$(date -Is) exit 0; $(tail -1 $D/snapshot_compare.log)" >> $D/status.log
