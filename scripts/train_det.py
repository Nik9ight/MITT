"""Train the YOLO11 tool detector on CholecTrack20.

Target: DetA ~70.8-71.7 / MOTP ~85 (the paper's YOLOv7 detector level).

OOM policy (user instruction, 2026-10-14): never change the batch size automatically. Ultralytics normally halves the batch
and retries on a first-epoch CUDA OOM (DET02 was silently cut to batch 4 this way). Here that retry is disabled via a
callback (its retry counter is pinned at its limit), so an OOM ends the run with a clear message and exit code 3.

Step 30 (EXPERIMENT_PLAN v2 Phase B) options: --degrade smoke,specular,blur,fouling (procedural degradation augmentation,
degrade_aug.py, each with probability --degrade-p), --seed, --resume (continue an interrupted run from weights/last.pt with its
stored settings) and a done.json marker written when training finishes (segment scripts skip finished runs).
"""
import json
import time
import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(paths.PRETRAINED / "yolo11m.pt"))
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=832)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--name", required=True, help="experiment folder under experiments/det/, e.g. DET06_<description>")
    ap.add_argument("--data", default=str(paths.YOLO_DS / "YD2_remap" / "cholectrack20.yaml"),
                    help="YD1_misfiled-labels = pre-remap data (DET01-03); YD2/YD3 = corrected labels")
    ap.add_argument("--degrade", default="", help="comma list of degrade_aug kinds (smoke,specular,blur,fouling); empty = off")
    ap.add_argument("--degrade-p", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from experiments/det/<name>/weights/last.pt")
    ap.add_argument("--fraction", type=float, default=1.0, help="fraction of the train set (smoke tests only)")
    a = ap.parse_args()

    out = paths.DET / a.name
    if (out / "done.json").exists():
        print(f"{a.name}: already finished (done.json); nothing to do", flush=True)
        return
    if a.degrade:
        from degrade_aug import install
        install([k for k in a.degrade.split(",") if k], a.degrade_p)
        print(f"degradation augmentation: {a.degrade} with p {a.degrade_p}", flush=True)
    t0 = time.time()
    model = YOLO(str(out / "weights" / "last.pt") if a.resume else a.model)
    model.add_callback("on_train_epoch_start", lambda trainer: setattr(trainer, "_oom_retries", 3))  # no auto batch halving
    try:
        _train(model, a)
    except RuntimeError as e:
        msg = str(e)
        if "out of memory" in msg.lower() or "CUBLAS_STATUS_ALLOC_FAILED" in msg or "CUDNN_STATUS_INTERNAL_ERROR" in msg:
            print(f"OUT OF MEMORY at batch {a.batch}, imgsz {a.imgsz}, model {Path(a.model).name}. Stopping without changing "
                  f"any setting, as instructed. Details: {msg.splitlines()[0]}", flush=True)
            sys.exit(3)
        raise
    json.dump(dict(name=a.name, seed=a.seed, degrade=a.degrade, degrade_p=a.degrade_p, data=a.data, resumed=a.resume,
                   hours_this_session=round((time.time() - t0) / 3600, 3), finished=time.strftime("%Y-%m-%dT%H:%M:%S")),
              open(out / "done.json", "w"), indent=1)


def _train(model, a):
    if a.resume:
        model.train(resume=True)
        return
    model.train(
        data=a.data,
        epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
        project=str(paths.DET), name=a.name,
        device=0, workers=8, seed=a.seed, exist_ok=True, fraction=a.fraction,
        patience=a.patience, cache=False, val=True, plots=True,
        # surgical video: tools have no meaningful vertical flip, keep hflip modest
        fliplr=0.5, flipud=0.0, degrees=10.0, scale=0.5, mosaic=1.0, close_mosaic=10,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
    )


if __name__ == "__main__":
    main()
