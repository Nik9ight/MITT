#!/bin/bash
# TRK18 — YOLO11l @ 832 px; attempt 1 DET08 batch 16 (OOM), attempt 2 DET09 batch 8 (RESEARCH_LOG step 19, pre-registered 2026-11-03). VAL ONLY, no test run.
# train (GPU, hours) -> val cache @832 + DIR02 -> 486 base grid with the TRK16 post-processing fixed -> val selection vs DET07.
# On CUDA OOM, train_det.py exits 3 without changing any setting, and this script stops (user is asked).
P=/home/imran/anaconda3/envs/surgitrack/bin/python; W=/home/imran/Desktop/Surgi_Track/work; cd $W
E=TRK18_det-832_valsel; D=experiments/track/$E
S=data_prep/verification/snapshots/dataset_before_trk18b.tsv
$P scripts/dataset_snapshot.py $S > $D/snapshot_before.log 2>&1
echo "$(date -Is) DET09 training start (YOLO11l, 832, batch 8)" >> $D/status.log
(cd $W/external/pretrained && $P $W/scripts/train_det.py --name DET09_yolo11l-832_remap --model $W/external/pretrained/yolo11l.pt \
   --data $W/data_prep/yolo_datasets/YD2_remap/cholectrack20.yaml --imgsz 832 --batch 8 --epochs 60 --patience 15 \
   > $W/experiments/det/DET09.stdout.log 2>&1)
rc=$?
echo "$(date -Is) DET09 training exit $rc" >> $D/status.log
if [ $rc -ne 0 ]; then
  [ $rc -eq 3 ] && echo "$(date -Is) OUT OF MEMORY at batch 8: stopped, nothing changed; ask the user" >> $D/status.log
  exit $rc
fi
set -e
$P scripts/cache_val.py --det DET09_yolo11l-832_remap --est DIR02_fsl_pad050_letterbox_wcbal --imgsz 832 \
   --out CACHE17_val-dets-dirfeat_DET09-DIR02 > $D/cache17.log 2>&1
echo "$(date -Is) val cache done; grid start" >> $D/status.log
nice -n 10 $P scripts/grid_hbgm.py --split val --exp $E/val_DET09 --bank --val-cache CACHE17_val-dets-dirfeat_DET09-DIR02 \
   --fixed st_gap=3.0 st_cls=True st_icorp=30.0 st_op=0.2 st_op_unit=vis > $D/grid_DET09.log 2>&1
echo "$(date -Is) grid done" >> $D/status.log
$P scripts/select_candidates.py --exp $E --cands C0=../TRK17_det-tta-wbf_valsel/val_C0_DET07 C1=val_DET09 > $D/selection.log 2>&1
$P scripts/dataset_snapshot.py $D/snapshot_after.tsv > $D/snapshot_after.log 2>&1
$P scripts/dataset_snapshot.py $S $D/snapshot_after.tsv > $D/snapshot_compare.log 2>&1
echo "$(date -Is) exit 0; $(tail -1 $D/snapshot_compare.log)" >> $D/status.log
