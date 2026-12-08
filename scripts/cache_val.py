"""Detections + direction features for the VALIDATION split at 1 fps (input for HBGM tuning protocol A, §2.9).

Same models and settings as the test caches: detector Run 1R (imgsz 640, conf >= 0.01, NMS IoU 0.7, fp16) and the
direction estimator (pad / resize from its config). The sequence is the annotated frames in order (corrected labels via
labels.py: VID30's frames use VID31.json), i.e. sequence index i <-> original frame keys[i], matching gt/*-val frame_map.
Val PNGs contain no "Out of Body" screens (checked 2026-10-02), so nothing is dropped.
Read-only on the dataset; writes experiments/cache/<out>/<VID>.npz.
Step 18 options: --augment (detector test-time augmentation) and --fuse (no detector run: weighted boxes fusion, wbf.py, of
the boxes stored in existing val caches; direction features are then recomputed on the fused boxes).
"""
import json, sys
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from crops import box_geom, padded_crop  # noqa: E402
from direction_model import DirectionEstimator  # noqa: E402
from labels import DATA_ROOT, load_labels, videos  # noqa: E402
from train_direction import MEAN, STD, letterbox  # noqa: E402
from wbf import wbf  # noqa: E402

W, H = 854, 480


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default=paths.DET_RUN.name, help="detector experiment under experiments/det/")
    ap.add_argument("--est", default=paths.DIR_RUN.name, help="direction estimator under experiments/dir/")
    ap.add_argument("--out", default=paths.CACHE_VAL.name, help="output cache folder under experiments/cache/")
    ap.add_argument("--imgsz", type=int, default=640, help="detector inference size (its training resolution)")
    ap.add_argument("--iou", type=float, default=paths.DET_NMS_IOU, help="detector NMS IoU (pipeline: paths.DET_NMS_IOU; before step 24: 0.7)")
    ap.add_argument("--augment", action="store_true", help="detector test-time augmentation (Ultralytics augment=True)")
    ap.add_argument("--fuse", nargs="+", default=None, help="val caches whose boxes are fused with WBF instead of running --det")
    a = ap.parse_args()
    det = None if a.fuse else YOLO(str(paths.DET / a.det / "weights" / "best.pt"))
    est_dir = paths.DIR / a.est
    cfg = json.load(open(est_dir / "config.json"))
    est = DirectionEstimator(pretrained=False, geom=cfg.get("geom", False), attn=cfg.get("attn", "global")).cuda().eval()
    est.load_state_dict(torch.load(est_dir / "best.pt", map_location="cuda"))
    mean = torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1); std = torch.tensor(STD, device="cuda").view(1, 3, 1, 1)
    out_dir = paths.CACHE / a.out
    if any(out_dir.glob("*.npz")):
        raise SystemExit(f"{out_dir} already has caches; refusing to overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)
    for vd in videos(DATA_ROOT / "Validation"):
        keys = sorted(int(k) for k in load_labels(vd)["annotations"])
        if a.fuse:
            src = [np.load(paths.CACHE / c / f"{vd.name}.npz") for c in a.fuse]
            assert all(np.array_equal(z["orig_frame"], keys) for z in src)
        F, B, C, K, FE, OP = [], [], [], [], [], []
        for s in range(0, len(keys), 32):
            imgs = [cv2.imread(str(vd / "Frames" / f"{k:06d}.png")) for k in keys[s:s + 32]]
            if a.fuse:  # per frame: (xyxy, conf, cls) fused over the source caches
                res = []
                for t in range(s, s + len(imgs)):
                    sel = [z["frame"] == t for z in src]
                    res.append(wbf([z["xyxy"][m] for z, m in zip(src, sel)], [z["conf"][m] for z, m in zip(src, sel)],
                                   [z["cls"][m].astype(int) for z, m in zip(src, sel)], len(src)))
            else:
                res = [(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy())
                       for r in det.predict(imgs, imgsz=a.imgsz, conf=0.01, iou=a.iou, half=True, augment=a.augment,
                                            verbose=False, device=0)]
            for i, (img, (xyxy, conf, cls)) in enumerate(zip(imgs, res)):
                n = len(xyxy)
                if not n:
                    continue
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB); crops = []; geoms = []
                for x1, y1, x2, y2 in xyxy:
                    bn = (x1 / W, y1 / H, (x2 - x1) / W, (y2 - y1) / H)
                    geoms.append(box_geom(bn))
                    c = padded_crop(rgb, bn, cfg["pad"])
                    crops.append(letterbox(c) if cfg["resize"] == "letterbox" else cv2.resize(c, (224, 224)))
                cls = cls.astype(np.int64)
                x = torch.from_numpy(np.stack(crops)).cuda().permute(0, 3, 1, 2).float() / 255
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    logits, feat, _ = est((x - mean) / std, torch.from_numpy(cls).cuda(), torch.from_numpy(np.stack(geoms)).cuda())
                F.append(np.full(n, s + i, np.int32)); B.append(xyxy.astype(np.float32))
                C.append(conf.astype(np.float32)); K.append(cls.astype(np.int8))
                FE.append(feat.float().cpu().numpy().astype(np.float16))
                OP.append(torch.softmax(logits.float(), 1).cpu().numpy().astype(np.float16))
        np.savez_compressed(out_dir / f"{vd.name}.npz", frame=np.concatenate(F), xyxy=np.concatenate(B),
                            conf=np.concatenate(C), cls=np.concatenate(K), feat=np.concatenate(FE),
                            op_prob=np.concatenate(OP), orig_frame=np.array(keys), n_frames=len(keys))
        print(f"{vd.name}: {len(keys)} frames, {sum(map(len, F))} dets", flush=True)


if __name__ == "__main__":
    main()
