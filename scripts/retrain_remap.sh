#!/bin/bash
# Retrain runs 1 and 2 on corrected labels; identical hyperparameters, only the data changes.
P=/home/imran/anaconda3/envs/surgitrack/bin/python
W=/home/imran/Desktop/Surgi_Track/work
cd $W/scripts
$P train_det.py --data $W/yolo_remap/cholectrack20.yaml     --imgsz 640 --batch 16 --epochs 60 --patience 15 --name yolo11m_640_remap    > $W/train_det_640_remap.log 2>&1
echo "run1 exit $?" >> $W/retrain_remap.status
$P train_det.py --data $W/yolo_remap_neg/cholectrack20.yaml --imgsz 832 --batch 8  --epochs 80 --patience 25 --name yolo11m_832neg_remap > $W/train_det_832neg_remap.log 2>&1
echo "run2 exit $?" >> $W/retrain_remap.status
