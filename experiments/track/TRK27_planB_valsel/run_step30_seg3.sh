#!/bin/bash
# Phase B, SEGMENT 3 of 3 (RESEARCH_LOG step 30). VAL ONLY. Needs segments 1 and 2. Estimated GPU time ~9.8 h (3 detector runs
# ~3.2 h on the 10.6% larger YD5, 3 val caches), plus ~1 h CPU-only for the last 486-config grid. Relaunch after an interruption.
#   B1e = the B1a-d augmentations that passed their screens + challenge-balanced sampling (YD5), 3 seeds -> 486-grids -> decision
SEG=seg3; source "$(dirname "$0")/common.sh"
for f in B3 B1a B1b B1c B1d; do [ -f $D/decisions/$f.json ] || fail "segment 2 is not finished (decision $f missing); run run_step30_seg2.sh"; done
segment_start
KINDS=$($P scripts/plan_phaseB.py get --key b1e_kinds)
DIRS=$($P scripts/plan_phaseB.py get --key dir)
AUG=""; [ -n "$KINDS" ] && AUG="--degrade $KINDS"
say "B1e: augmentations '${KINDS:-none passed}' + balanced sampling (YD5); val caches with $DIRS"
YD5=$W/data_prep/yolo_datasets/YD5_remap-challenge-bal/cholectrack20.yaml
for s in 0 1 2; do
  train_det DET1$((4 + s))_b1e-union-bal_s$s --data $YD5 $AUG --seed $s
  C=CACHE3$((4 + s))_val-dets-dirfeat_DET1$((4 + s))-nms03-$(short $DIRS)
  make_cache $C DET1$((4 + s))_b1e-union-bal_s$s $DIRS
  eval_grid_bg B1e_s$s $C
done
wait_bg
decide B1e --tags B1e_s0 B1e_s1 B1e_s2 --runs DET14_b1e-union-bal_s0 DET15_b1e-union-bal_s1 DET16_b1e-union-bal_s2
segment_end
say "SEGMENT 3 COMPLETE. Phase B decisions in $D/decisions/; stack: $($P scripts/plan_phaseB.py get --key det) + $($P scripts/plan_phaseB.py get --key dir)"
