"""One-off reorganisation of work/ into stage folders with experiment IDs (2026-10-25).
Pure renames on one filesystem (no copies). Refuses to overwrite. Writes meta/reorg_manifest_2026-10-25.json (old -> new).
Only deletion: scripts/yolo11m.pt and scripts/weights/yolo26n.pt, byte-identical duplicates (md5 checked) of files kept.
"""
import hashlib, json, os, shutil
from pathlib import Path

W = Path("/home/imran/Desktop/Surgi_Track/work")
moves = []


def mv(old, new):
    o, n = W / old, W / new
    if not o.exists():
        raise SystemExit(f"missing source: {old}")
    if n.exists():
        raise SystemExit(f"target exists, refusing: {new}")
    n.parent.mkdir(parents=True, exist_ok=True)
    os.rename(o, n)
    moves.append([old, new])


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


# --- third-party code
mv("TrackEval", "external/TrackEval")
mv("cholectrack20_repo", "external/cholectrack20_repo")
mv("ref/ByteTrack", "external/ByteTrack")
mv("ref/BoT-SORT", "external/BoT-SORT")
mv("yolo11m.pt", "external/pretrained/yolo11m.pt")
mv("weights/yolo26n.pt", "external/pretrained/yolo26n.pt")
for dup, keep in (("scripts/yolo11m.pt", "external/pretrained/yolo11m.pt"),
                  ("scripts/weights/yolo26n.pt", "external/pretrained/yolo26n.pt")):
    assert md5(W / dup) == md5(W / keep), dup
    os.remove(W / dup); moves.append([dup, f"DELETED (identical duplicate of {keep})"])

# --- data derived from the dataset (regenerable)
mv("gt", "data_prep/gt_mot")
mv("oob", "data_prep/oob")
mv("gmc", "data_prep/gmc")
mv("cache_gmc.log", "data_prep/gmc/cache_gmc.log")
mv("yolo", "data_prep/yolo_datasets/YD1_misfiled-labels")
mv("yolo_remap", "data_prep/yolo_datasets/YD2_remap")
mv("yolo_remap_neg", "data_prep/yolo_datasets/YD3_remap-neg")
mv("dataset_verification.json", "data_prep/verification/dataset_verification.json")
mv("remap_check", "data_prep/verification/remap_check")
mv("snapshots", "data_prep/verification/snapshots")
mv("verify_dataset.py", "scripts/verify_dataset.py")
mv("render_vid30_remap.py", "scripts/render_vid30_remap.py")

# --- detector experiments
D = "experiments/det/"
mv("runs/yolo11m_640", D + "DET01_yolo11m-640_misfiled")
mv("train_det.log", D + "DET01_yolo11m-640_misfiled/train.log")
mv("eval_test_yolo11m_640.log", D + "DET01_yolo11m-640_misfiled/eval_test.log")
mv("runs/detect/runs/detect/reval_yolo11m_640_yolo", D + "DET01_yolo11m-640_misfiled/reval_on_YD1-val")
mv("runs/detect/runs/detect/reval_yolo11m_640_yolo_remap", D + "DET01_yolo11m-640_misfiled/reval_on_YD2-val")
mv("runs/yolo11m_832", D + "DET02_yolo11m-832_aborted-oom")
mv("runs/yolo11m_832neg", D + "DET03_yolo11m-832-neg_misfiled")
mv("train_det2.log", D + "DET03_yolo11m-832-neg_misfiled/train.log")
mv("eval_test.log", D + "DET03_yolo11m-832-neg_misfiled/eval_test.log")
mv("runs/detect/runs/detect/reval_yolo11m_832neg_yolo", D + "DET03_yolo11m-832-neg_misfiled/reval_on_YD1-val")
mv("runs/detect/runs/detect/reval_yolo11m_832neg_yolo_remap", D + "DET03_yolo11m-832-neg_misfiled/reval_on_YD2-val")
mv("runs/yolo11m_640_remap", D + "DET04_yolo11m-640_remap")
mv("train_det_640_remap.log", D + "DET04_yolo11m-640_remap/train.log")
mv("eval_test_yolo11m_640_remap.log", D + "DET04_yolo11m-640_remap/eval_test.log")
mv("runs/yolo11m_832neg_remap", D + "DET05_yolo11m-832-neg_remap")
mv("train_det_832neg_remap.log", D + "DET05_yolo11m-832-neg_remap/train.log")
mv("eval_test_yolo11m_832neg_remap.log", D + "DET05_yolo11m-832-neg_remap/eval_test.log")
mv("retrain_remap.status", D + "DET05_yolo11m-832-neg_remap/retrain_DET04_DET05.status")
mv("runs/detect/val", D + "_misc/ultralytics_val_default_dir")

# --- direction estimator
mv("runs/direction/fsl_pad050_letterbox", "experiments/dir/DIR01_fsl_pad050_letterbox")
mv("train_direction_fsl.log", "experiments/dir/DIR01_fsl_pad050_letterbox/stdout.log")

# --- caches (lineage in the name)
C = "experiments/cache/"
mv("dets/yolo11m_640_remap", C + "CACHE01_test-dets_DET04")
mv("cache_dets_640_remap.log", C + "CACHE01_test-dets_DET04/cache.log")
mv("dirfeat/yolo11m_640_remap/fsl_pad050_letterbox", C + "CACHE02_test-dirfeat_DET04-DIR01")
mv("cache_dirfeat.log", C + "CACHE02_test-dirfeat_DET04-DIR01/cache.log")
mv("dets_val/yolo11m_640_remap/fsl_pad050_letterbox", C + "CACHE03_val-dets-dirfeat_DET04-DIR01")

# --- tracking experiments: each folder is a self-contained TrackEval trackers root
T = "experiments/track/"
P = ("intraoperative", "intracorporeal", "visibility")
for tracker, exp in (("Perfect", "TRK01_gt-perfect"), ("GTdet-SORT", "TRK02_gtdet-sort"), ("ByteTrack", "TRK03_bytetrack"),
                     ("ByteTrack-keepOOB", "TRK04_bytetrack-keepoob"), ("BoT-SORT", "TRK05_botsort"),
                     ("SurgiTrack-B", "TRK06_hbgm-B-defaults")):
    for p in P:
        for split in ("test", "val"):
            src = f"trackers/CholecTrack20-{p}-{split}/{tracker}"
            if (W / src).exists():
                mv(src, T + f"{exp}/CholecTrack20-{p}-{split}/{tracker}")
for split in ("test", "val"):
    for ext in ("json", "pkl"):
        mv(f"trackers/results/{split}/SurgiTrack-B.{ext}", T + f"TRK06_hbgm-B-defaults/results/{split}/SurgiTrack-B.{ext}")
mv("trackers_grid", T + "TRK07_hbgm-grid-protocols-A-D")
mv("grid_val.log", T + "TRK07_hbgm-grid-protocols-A-D/grid_val.log")
mv("grid_test.log", T + "TRK07_hbgm-grid-protocols-A-D/grid_test.log")

# --- analysis
mv("analysis/errors_A.json", "experiments/analysis/ANA01_errors_TRK07-A/errors_A.json")

# --- remove now-empty leftovers (only if empty)
for d in ("runs/detect/runs/detect", "runs/detect/runs", "runs/detect", "runs/direction", "runs", "ref", "weights",
          "scripts/weights", "configs", "dets", "dirfeat/yolo11m_640_remap", "dirfeat", "dets_val/yolo11m_640_remap",
          "dets_val", "analysis"):
    for split_dir in ([] if d != "runs" else []):
        pass
    p = W / d
    if p.exists() and not any(p.iterdir()):
        p.rmdir(); moves.append([d, "REMOVED (empty)"])
for sub in sorted((W / "trackers").rglob("*"), key=lambda x: -len(x.parts)):
    if sub.is_dir() and not any(sub.iterdir()):
        sub.rmdir()
if (W / "trackers").exists() and not any((W / "trackers").iterdir()):
    (W / "trackers").rmdir(); moves.append(["trackers", "REMOVED (empty)"])

json.dump(moves, open(W / "meta" / "reorg_manifest_2026-10-25.json", "w"), indent=1)
print(f"{len(moves)} entries -> meta/reorg_manifest_2026-10-25.json")
