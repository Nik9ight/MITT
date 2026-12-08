#!/bin/bash
# Phase B, SEGMENT 2 of 3 (RESEARCH_LOG step 30). VAL ONLY. Needs segment 1. Estimated GPU time ~8.2 h (3 DIR runs ~0.7 h,
# 5 val caches, 2 detector runs ~2.9 h). Relaunch after an interruption: finished steps are skipped.
#   B3 gradual freezing (3 seeds; with B2's SupCon if B2 was accepted) -> 486-grids (CPU, background) -> decision
#   B1c (blur) and B1d (fouled lens) detector screens -> val caches with the stack's estimator -> screen decisions
SEG=seg2; source "$(dirname "$0")/common.sh"
for f in B2 B1a B1b; do [ -f $D/decisions/$f.json ] || fail "segment 1 is not finished (decision $f missing); run run_step30_seg1.sh"; done
segment_start
DET0=$($P scripts/plan_phaseB.py get --key det)
SC=$($P scripts/plan_phaseB.py get --key supcon)
EXTRA=""; [ "$SC" != "0.0" ] && EXTRA="--supcon $SC"
say "B3 recipe: DIR02 + --gfz ${EXTRA:-(no SupCon: B2 not accepted)}"
for s in 0 1 2; do train_dir DIR1${s}_b3-gfz_s$s --gfz --seed $s $EXTRA; done
for s in 0 1 2; do make_cache CACHE$((29 + s))_val-dets-dirfeat_$(short $DET0)-nms03-DIR1$s $DET0 DIR1${s}_b3-gfz_s$s; done
for s in 0 1 2; do eval_grid_bg B3_s$s CACHE$((29 + s))_val-dets-dirfeat_$(short $DET0)-nms03-DIR1$s; done

train_det DET12_b1c-blur_s0 --degrade blur --seed 0
train_det DET13_b1d-fouling_s0 --degrade fouling --seed 0

wait_bg
decide B3 --tags B3_s0 B3_s1 B3_s2 --runs DIR10_b3-gfz_s0 DIR11_b3-gfz_s1 DIR12_b3-gfz_s2
DIRS=$($P scripts/plan_phaseB.py get --key dir)
make_cache CACHE32_val-dets-dirfeat_DET12-nms03-$(short $DIRS) DET12_b1c-blur_s0 $DIRS
make_cache CACHE33_val-dets-dirfeat_DET13-nms03-$(short $DIRS) DET13_b1d-fouling_s0 $DIRS
eval_quick B1c_s0 CACHE32_val-dets-dirfeat_DET12-nms03-$(short $DIRS)
eval_quick B1d_s0 CACHE33_val-dets-dirfeat_DET13-nms03-$(short $DIRS)
decide B1c --tags B1c_s0
decide B1d --tags B1d_s0
segment_end
say "SEGMENT 2 COMPLETE. B1e kinds: '$($P scripts/plan_phaseB.py get --key b1e_kinds)' + balanced sampling. Next: run_step30_seg3.sh"
