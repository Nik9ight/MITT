#!/bin/bash
# DET06 candidate pipeline (RESEARCH_LOG step 12, pre-registered): caches -> val grid with bank -> protocol A once on test.
set -e
P=/home/imran/anaconda3/envs/surgitrack/bin/python; W=/home/imran/Desktop/Surgi_Track/work; cd $W
E=TRK11_hbgm-idbank-DET06-protocolA; L=$W/experiments/track/$E; S=$W/data_prep/verification/snapshots
DET=DET06_yolo11m-640_remap-rfs0.2; DIRR=DIR01_fsl_pad050_letterbox
C1=CACHE04_test-dets_DET06; C2=CACHE05_test-dirfeat_DET06-DIR01; C3=CACHE06_val-dets-dirfeat_DET06-DIR01
step(){ echo "[$(date +%H:%M)] $1" >> $L/pipeline.status; }
step "start"; $P scripts/dataset_snapshot.py $S/dataset_before_trk11.tsv
step "CACHE04 test detections";  $P scripts/cache_dets.py experiments/det/$DET/weights/best.pt 640 --out $C1 2>&1 | grep -v -i "half. is deprecated" > $L/cache04.log; mv $L/cache04.log experiments/cache/$C1/cache.log
step "CACHE05 direction features"; $P scripts/cache_dirfeat.py --dets $C1 --est $DIRR --out $C2 > $L/cache05.log 2>&1; mv $L/cache05.log experiments/cache/$C2/cache.log
step "CACHE06 val caches"; mkdir -p experiments/cache/$C3; $P scripts/cache_val.py --det $DET --est $DIRR --out $C3 > experiments/cache/$C3/cache.log 2>&1
step "DET06 test detection eval"; $P scripts/eval_det_test.py experiments/det/$DET/weights/best.pt 640 > experiments/det/$DET/eval_test.log 2>&1
step "val grid with bank"; $P scripts/grid_hbgm.py --split val --exp $E --bank --test-dets $C1 --test-dirfeat $C2 --val-cache $C3 2>&1 | grep --line-buffered -E "^\[|capacity" > $L/grid_val.log
step "protocol A on test"; $P scripts/protocol_a.py --exp $E --bank --test-dets $C1 --test-dirfeat $C2 --val-cache $C3 2>&1 | grep -E "^A =|^test HOTA" > $L/protocol_A.txt
$P scripts/dataset_snapshot.py $S/dataset_after_trk11.tsv; $P scripts/dataset_snapshot.py $S/dataset_before_trk11.tsv $S/dataset_after_trk11.tsv | tail -1 >> $L/pipeline.status
step "done"
