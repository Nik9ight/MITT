#!/bin/bash
# DET06 / DET07 (RESEARCH_LOG step 12). Sequential: YOLO11l may need most of the GPU. Recipe = DET04 except the change under test.
P=/home/imran/anaconda3/envs/surgitrack/bin/python
W=/home/imran/Desktop/Surgi_Track/work
cd $W/external/pretrained   # Ultralytics' AMP check looks for yolo26n.pt in the working dir
$P $W/scripts/train_det.py --name DET06_yolo11m-640_remap-rfs0.2 --model $W/external/pretrained/yolo11m.pt \
   --data $W/data_prep/yolo_datasets/YD4_remap-rfs0.2/cholectrack20.yaml --imgsz 640 --batch 16 --epochs 60 --patience 15 \
   > $W/experiments/det/DET06.stdout.log 2>&1
echo "DET06 exit $?" >> $W/experiments/det/run_DET06_DET07.status
$P $W/scripts/train_det.py --name DET07_yolo11l-640_remap --model $W/external/pretrained/yolo11l.pt \
   --data $W/data_prep/yolo_datasets/YD2_remap/cholectrack20.yaml --imgsz 640 --batch 16 --epochs 60 --patience 15 \
   > $W/experiments/det/DET07.stdout.log 2>&1
echo "DET07 exit $?" >> $W/experiments/det/run_DET06_DET07.status
