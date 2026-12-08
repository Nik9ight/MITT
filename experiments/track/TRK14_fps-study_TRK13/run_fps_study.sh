#!/bin/bash
# TRK14 — frame-rate study of the headline model (RESEARCH_LOG step 15, pre-registered 2026-11-01). NOT run yet.
# Same model + same val-selected settings as TRK13 at every rate; the tracker sees every 25th / 5th / every frame.
# CPU only (reads the cached 25 fps detections + features), ~1 min per rate. Dataset is not read.
set -e
P=/home/imran/anaconda3/envs/surgitrack/bin/python; W=/home/imran/Desktop/Surgi_Track/work; cd $W
E=TRK14_fps-study_TRK13
A="w_dir=0.25 match_thresh=0.8 rec_thresh=1.0 same_dir=0.1 new_thresh=0.7 interp_sec=0.8"   # = TRK13 protocol-A config
C="--test-dets CACHE12_test-dets_DET07 --test-dirfeat CACHE13_test-dirfeat_DET07-DIR02 --val-cache CACHE09_val-dets-dirfeat_DET07-DIR02"
for spec in "25:SurgiTrack_1fps" "5:SurgiTrack_5fps" "1:SurgiTrack_25fps"; do
  stride=${spec%%:*}; name=${spec#*:}
  echo "== $name (stride $stride)"
  $P scripts/run_hbgm.py --split test --exp $E --name $name --bank --stride $stride $C --set $A 2>&1 \
     | grep -E "^(===|intraop|intracorp|visib|mean)" | tee experiments/track/$E/$name.txt
done
# check: SurgiTrack_25fps must reproduce TRK13 exactly (57.1 / 46.0 / 59.6, mean 54.24)
