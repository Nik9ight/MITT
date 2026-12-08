#!/bin/bash
# Phase B, SEGMENT 1 of 3 (RESEARCH_LOG step 30). VAL ONLY. Estimated GPU time ~8.9 h (4 DIR runs ~0.7 h, 6 val caches ~3 min,
# 2 detector runs ~2.9 h). Relaunch after an interruption: finished steps are skipped, interrupted training resumes.
#   B2 SupCon: lambda 0.1 and 0.5 (seed 0) -> lambda by val intracorp AssA -> seeds 1, 2 -> 486-grids (CPU, background) -> decision
#   B1a (smoke) and B1b (specular) detector screens (1 seed each) -> val caches with the stack's estimator -> screen decisions
SEG=seg1; source "$(dirname "$0")/common.sh"
segment_start
DET0=$($P scripts/plan_phaseB.py get --key det)

train_dir DIR06_b2-supcon0.1_s0 --supcon 0.1 --seed 0
train_dir DIR07_b2-supcon0.5_s0 --supcon 0.5 --seed 0
make_cache CACHE23_val-dets-dirfeat_DET07-nms03-DIR06 $DET0 DIR06_b2-supcon0.1_s0
make_cache CACHE24_val-dets-dirfeat_DET07-nms03-DIR07 $DET0 DIR07_b2-supcon0.5_s0
eval_quick B2_l0.1_s0 CACHE23_val-dets-dirfeat_DET07-nms03-DIR06
eval_quick B2_l0.5_s0 CACHE24_val-dets-dirfeat_DET07-nms03-DIR07
[ -f $D/decisions/b2_lambda.json ] || planb lambda > $D/logs/lambda.log || fail "lambda choice"
LAM=$($P -c "import json; print(json.load(open('$D/decisions/b2_lambda.json'))['chosen'])")
say "B2 lambda = $LAM (val intracorp AssA, seed 0)"
if [ "$LAM" = "0.1" ]; then S0TAG=B2_l0.1_s0; S0RUN=DIR06_b2-supcon0.1_s0; S0C=CACHE23_val-dets-dirfeat_DET07-nms03-DIR06
else S0TAG=B2_l0.5_s0; S0RUN=DIR07_b2-supcon0.5_s0; S0C=CACHE24_val-dets-dirfeat_DET07-nms03-DIR07; fi
train_dir DIR08_b2-supcon-sel_s1 --supcon $LAM --seed 1
train_dir DIR09_b2-supcon-sel_s2 --supcon $LAM --seed 2
make_cache CACHE25_val-dets-dirfeat_DET07-nms03-DIR08 $DET0 DIR08_b2-supcon-sel_s1
make_cache CACHE26_val-dets-dirfeat_DET07-nms03-DIR09 $DET0 DIR09_b2-supcon-sel_s2
eval_grid_bg $S0TAG $S0C
eval_grid_bg B2_s1 CACHE25_val-dets-dirfeat_DET07-nms03-DIR08
eval_grid_bg B2_s2 CACHE26_val-dets-dirfeat_DET07-nms03-DIR09

train_det DET10_b1a-smoke_s0 --degrade smoke --seed 0
train_det DET11_b1b-specular_s0 --degrade specular --seed 0

wait_bg
decide B2 --tags $S0TAG B2_s1 B2_s2 --runs $S0RUN DIR08_b2-supcon-sel_s1 DIR09_b2-supcon-sel_s2
DIRS=$($P scripts/plan_phaseB.py get --key dir)
make_cache CACHE27_val-dets-dirfeat_DET10-nms03-$(short $DIRS) DET10_b1a-smoke_s0 $DIRS
make_cache CACHE28_val-dets-dirfeat_DET11-nms03-$(short $DIRS) DET11_b1b-specular_s0 $DIRS
eval_quick B1a_s0 CACHE27_val-dets-dirfeat_DET10-nms03-$(short $DIRS)
eval_quick B1b_s0 CACHE28_val-dets-dirfeat_DET11-nms03-$(short $DIRS)
decide B1a --tags B1a_s0
decide B1b --tags B1b_s0
segment_end
say "SEGMENT 1 COMPLETE. Next: run_step30_seg2.sh"
