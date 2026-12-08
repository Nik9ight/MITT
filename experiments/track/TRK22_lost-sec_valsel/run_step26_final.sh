#!/bin/bash
# FINAL TEST EVALUATION of the TRK22 pipeline — RESEARCH_LOG step 26 (user request 2026-11-16). Test is scored ONCE.
# CACHE19: DET07 over all 8 test mp4s at 25 fps, NMS 0.3 (GPU, ~30 min; resumable)  -> CACHE20: DIR02 features (GPU, ~20 min; resumable)
# -> score_final_test.py: val gate (67.0103 exactly), then test once -> final_test/ (refuses a second run).
set -e -o pipefail
P=/home/imran/anaconda3/envs/surgitrack/bin/python; W=/home/imran/Desktop/Surgi_Track/work; cd $W
D=experiments/track/TRK22_lost-sec_valsel
C19=CACHE19_test-dets_DET07-nms03; C20=CACHE20_test-dirfeat_DET07-nms03-DIR02
S=data_prep/verification/snapshots/dataset_before_step26.tsv
say() { echo "$(date -Is) $*" | tee -a $D/final_status.log; }

[ -f $S ] || $P scripts/dataset_snapshot.py $S > $D/final_snapshot_before.log 2>&1
say "GPU: $(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader)"
say "$C19: test detections, DET07, NMS 0.3, 25 fps"
mkdir -p experiments/cache/$C19
$P scripts/cache_dets.py $W/experiments/det/DET07_yolo11l-640_remap/weights/best.pt 640 --conf 0.01 --iou 0.3 --out $C19 \
   2>&1 | tee -a experiments/cache/$C19/cache.log
say "$C20: DIR02 features for $C19"
mkdir -p experiments/cache/$C20
$P scripts/cache_dirfeat.py --est DIR02_fsl_pad050_letterbox_wcbal --dets $C19 --out $C20 --procs 4 2>&1 | tee -a experiments/cache/$C20/cache.log
say "caches done; val gate + test (once)"
$P scripts/score_final_test.py 2>&1 | grep -v -e "^$" -e "Config:" -e "THRESHOLD" -e "PRINT_CONFIG" -e "^Evaluating" -e "BURST" | tee $D/final_test.log
$P scripts/dataset_snapshot.py $D/final_snapshot_after.tsv > $D/final_snapshot_after.log 2>&1
$P scripts/dataset_snapshot.py $S $D/final_snapshot_after.tsv > $D/final_snapshot_compare.log 2>&1
say "exit 0; $(tail -1 $D/final_snapshot_compare.log)"
