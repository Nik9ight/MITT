#!/bin/bash
# TRK21 — verification of the remaining PAPER_VALIDATION.md findings, RESEARCH_LOG step 23 (pre-registered 2026-11-16).
# Val only (no test). GPU: one val cache at NMS 0.3 (CACHE18). CPU: tracking variants. Dataset read-only.
set -e -o pipefail
P=/home/imran/anaconda3/envs/surgitrack/bin/python; W=/home/imran/Desktop/Surgi_Track/work; cd $W
E=TRK21_paper-findings_valcheck; D=experiments/track/$E; C=CACHE18_val-dets-dirfeat_DET07-nms03-DIR02
S=data_prep/verification/snapshots/dataset_before_trk21.tsv
[ -f $S ] || $P scripts/dataset_snapshot.py $S > $D/snapshot_before.log 2>&1   # resumable: keep the first before-snapshot
echo "$(date -Is) unit tests" >> $D/status.log
$P -B scripts/test_hbgm_fixes.py > $D/unit_tests.log 2>&1
echo "$(date -Is) val cache $C (NMS 0.3)" >> $D/status.log
ls experiments/cache/$C/VID110.npz experiments/cache/$C/VID30.npz >/dev/null 2>&1 || $P scripts/cache_val.py --det DET07_yolo11l-640_remap --est DIR02_fsl_pad050_letterbox_wcbal --out $C --iou 0.3 > $D/cache_nms03.log 2>&1
echo "$(date -Is) val runs" >> $D/status.log
nice -n 10 $P scripts/verify_findings.py --exp $E --nms-cache $C 2>&1 | grep -v -e "^$" -e "Config:" -e "THRESHOLD" -e "PRINT_CONFIG" -e "^Evaluating" -e "BURST" > $D/verify_findings.log
echo "$(date -Is) val runs done" >> $D/status.log
$P scripts/dataset_snapshot.py $D/snapshot_after.tsv > $D/snapshot_after.log 2>&1
$P scripts/dataset_snapshot.py $S $D/snapshot_after.tsv > $D/snapshot_compare.log 2>&1
echo "$(date -Is) exit 0; $(tail -1 $D/snapshot_compare.log)" >> $D/status.log
