#!/bin/bash
# TRK23 — direction estimator with image-dependent Q/V (DIR05), RESEARCH_LOG step 25 (pre-registered 2026-11-16). VAL ONLY, no test.
# train DIR05 (GPU, ~1 h) -> val cache CACHE21 (DET07 NMS 0.3 + DIR05) -> 486 base grid for DIR02 and DIR05 in parallel (CPU, ~20 min)
# -> val selection (select_candidates.py) -> gate + report (report_step25.py).
# On CUDA OOM, train_direction.py exits 3 without changing any setting, and this script stops (the user is asked).
P=/home/imran/anaconda3/envs/surgitrack/bin/python; W=/home/imran/Desktop/Surgi_Track/work; cd $W
E=TRK23_dir-image-attn_valsel; D=experiments/track/$E
N=DIR05_fsl_pad050_letterbox_wcbal_attnimg; C=CACHE21_val-dets-dirfeat_DET07-nms03-DIR05
S=data_prep/verification/snapshots/dataset_before_trk23.tsv
FIXED="st_gap=3.0 st_cls=True st_icorp=30.0 st_op=0.2 st_op_unit=vis kf_sec=1.0 ema_sec=True lost_sec=7.0"
say() { echo "$(date -Is) $*" | tee -a $D/status.log; }

[ -f $S ] || $P scripts/dataset_snapshot.py $S > $D/snapshot_before.log 2>&1
say "GPU before training: $(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader)"
say "$N training start (DIR02 recipe + --attn image)"
$P scripts/train_direction.py --name $N --pad 0.5 --resize letterbox --batch 32 --epochs 132 --patience 20 --lr 3e-4 \
   --balance within_class --weight-cap 10.0 --attn image 2>&1 | tee $W/experiments/dir/$N.stdout.log
rc=${PIPESTATUS[0]}
say "$N training exit $rc"
if [ $rc -ne 0 ]; then
  [ $rc -eq 3 ] && say "OUT OF MEMORY at batch 32: stopped, nothing changed; ask the user"
  exit $rc
fi
set -e -o pipefail
say "val cache $C"
$P scripts/cache_val.py --det DET07_yolo11l-640_remap --est $N --out $C --iou 0.3 2>&1 | tee $D/cache21.log
say "486 base grids start (DIR02 on CACHE18, DIR05 on $C, in parallel)"
nice -n 10 $P scripts/grid_hbgm.py --split val --exp $E/val_DIR02 --bank --val-cache CACHE18_val-dets-dirfeat_DET07-nms03-DIR02 \
   --fixed $FIXED > $D/grid_DIR02.log 2>&1 &
p0=$!
nice -n 10 $P scripts/grid_hbgm.py --split val --exp $E/val_DIR05 --bank --val-cache $C --fixed $FIXED > $D/grid_DIR05.log 2>&1 &
p1=$!
while kill -0 $p0 2>/dev/null || kill -0 $p1 2>/dev/null; do
  sleep 60; say "grid progress: DIR02 $(tail -1 $D/grid_DIR02.log | cut -d' ' -f1) DIR05 $(tail -1 $D/grid_DIR05.log | cut -d' ' -f1)"
done
wait $p0; wait $p1
say "grids done; selection"
$P scripts/select_candidates.py --exp $E --cands C0=val_DIR02 C1=val_DIR05 2>&1 | grep -v BURST | tee $D/selection.log
$P scripts/report_step25.py --exp $E 2>&1 | grep -v BURST | tee $D/report.log
$P scripts/dataset_snapshot.py $D/snapshot_after.tsv > $D/snapshot_after.log 2>&1
$P scripts/dataset_snapshot.py $S $D/snapshot_after.tsv > $D/snapshot_compare.log 2>&1
say "exit 0; $(tail -1 $D/snapshot_compare.log)"
