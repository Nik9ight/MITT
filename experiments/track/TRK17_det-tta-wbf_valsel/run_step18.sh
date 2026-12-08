#!/bin/bash
# TRK17 — detection without retraining: TTA and WBF ensembles (RESEARCH_LOG step 18, pre-registered 2026-11-03). VAL ONLY.
# Fully scripted: val caches (GPU, minutes) -> 486-config base grid per candidate with the TRK16 post-processing fixed (CPU,
# 4 grids in parallel) -> selection.json. No test run. Reads the val PNGs (read-only) and existing val caches.
set -e
P=/home/imran/anaconda3/envs/surgitrack/bin/python; W=/home/imran/Desktop/Surgi_Track/work; cd $W
E=TRK17_det-tta-wbf_valsel; D=experiments/track/$E
S=data_prep/verification/snapshots/dataset_before_trk17.tsv
EST=DIR02_fsl_pad050_letterbox_wcbal
[ -f $S ] || $P scripts/dataset_snapshot.py $S > $D/snapshot_before.log 2>&1   # keep the first run's snapshot
echo "$(date -Is) caches start" >> $D/status.log
have() { [ -f experiments/cache/$1/VID30.npz ]; }   # resume: a finished cache is not rebuilt
have CACHE14_val-dets-dirfeat_DET07tta-DIR02 || $P scripts/cache_val.py --det DET07_yolo11l-640_remap --est $EST --augment --out CACHE14_val-dets-dirfeat_DET07tta-DIR02 > $D/cache14.log 2>&1
have CACHE15_val-dets-dirfeat_WBF-DET05-DET07-DIR02 || $P scripts/cache_val.py --est $EST --out CACHE15_val-dets-dirfeat_WBF-DET05-DET07-DIR02 \
   --fuse CACHE07_val-dets-dirfeat_DET05-DIR01 CACHE09_val-dets-dirfeat_DET07-DIR02 > $D/cache15.log 2>&1
have CACHE16_val-dets-dirfeat_WBF-DET04-05-06-07-DIR02 || $P scripts/cache_val.py --est $EST --out CACHE16_val-dets-dirfeat_WBF-DET04-05-06-07-DIR02 \
   --fuse CACHE03_val-dets-dirfeat_DET04-DIR01 CACHE07_val-dets-dirfeat_DET05-DIR01 CACHE06_val-dets-dirfeat_DET06-DIR01 \
          CACHE09_val-dets-dirfeat_DET07-DIR02 > $D/cache16.log 2>&1
echo "$(date -Is) caches done; grids start" >> $D/status.log
FIX="st_gap=3.0 st_cls=True st_icorp=30.0 st_op=0.2 st_op_unit=vis"   # TRK16 post-processing, fixed
for spec in C0_DET07:CACHE09_val-dets-dirfeat_DET07-DIR02 C1_DET07-tta:CACHE14_val-dets-dirfeat_DET07tta-DIR02 \
            C2_wbf-DET05-DET07:CACHE15_val-dets-dirfeat_WBF-DET05-DET07-DIR02 C3_wbf-DET04-07:CACHE16_val-dets-dirfeat_WBF-DET04-05-06-07-DIR02; do
  c=${spec%%:*}; cache=${spec#*:}
  nice -n 10 $P scripts/grid_hbgm.py --split val --exp $E/val_$c --bank --val-cache $cache --fixed $FIX >> $D/grid_$c.log 2>&1 &
done
wait
echo "$(date -Is) grids done" >> $D/status.log
$P scripts/select_candidates.py --exp $E --cands C0=val_C0_DET07 C1=val_C1_DET07-tta C2=val_C2_wbf-DET05-DET07 C3=val_C3_wbf-DET04-07 > $D/selection.log 2>&1
$P scripts/dataset_snapshot.py $D/snapshot_after.tsv > $D/snapshot_after.log 2>&1
$P scripts/dataset_snapshot.py $S $D/snapshot_after.tsv > $D/snapshot_compare.log 2>&1
echo "$(date -Is) exit 0; $(tail -1 $D/snapshot_compare.log)" >> $D/status.log
