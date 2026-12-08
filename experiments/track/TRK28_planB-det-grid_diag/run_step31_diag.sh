#!/bin/bash
# Step 31 diagnostic (RESEARCH_LOG step 31, pre-registered; report only). VAL ONLY, CPU only. DET10-13 (B1a-d) at their own
# 486-config grid maximum, then lost_sec 5/6/7/8 s (diag_det_grid.py). Grids resume (grid_hbgm.py skips finished configs).
P=/home/imran/anaconda3/envs/surgitrack/bin/python; W=/home/imran/Desktop/Surgi_Track/work; cd $W || exit 1
export PLANB_ROOT=$W/experiments/track/TRK28_planB-det-grid_diag PLANB_REGISTRY=/dev/null
D=$PLANB_ROOT; mkdir -p $D/logs
say() { echo "$(date -Is) $*" | tee -a $D/status.log; }
say "===== start (4 grids in parallel, nice 10)"
$P scripts/plan_phaseB.py init > $D/logs/init.log 2>&1
pids=()
while read tag cache; do
  say "$tag ($cache): eval + 486-config grid started"
  nice -n 10 $P scripts/plan_phaseB.py eval --tag $tag --val-cache $cache --grid > $D/logs/$tag.log 2>&1 &
  pids+=($!)
done <<LIST
D10_smoke CACHE27_val-dets-dirfeat_DET10-nms03-DIR02
D11_specular CACHE28_val-dets-dirfeat_DET11-nms03-DIR02
D12_blur CACHE32_val-dets-dirfeat_DET12-nms03-DIR02
D13_fouling CACHE33_val-dets-dirfeat_DET13-nms03-DIR02
LIST
ok=0; for p in "${pids[@]}"; do wait $p || ok=1; done
[ $ok -eq 0 ] || { say "STOPPED: a grid failed (see $D/logs)"; exit 1; }
say "grids finished; lost_sec sweep + report"
nice -n 10 $P scripts/diag_det_grid.py > $D/logs/report.log 2>&1 || { say "STOPPED: report failed (see $D/logs/report.log)"; exit 1; }
say "===== done; summary in $D/summary.json"
