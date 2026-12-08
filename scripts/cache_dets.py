"""Run the detector over EVERY frame of the 8 test mp4s (25 fps) and cache the detections.

Trackers consume full-rate video and are scored on the 1-in-25 annotated frames (RESEARCH_LOG §1.5);
caching once lets every tracker run on identical detections (§2.5).

Frame index = 0-based decode order, which equals the annotation keys (validated by eval_det_test.py).
Boxes are xyxy pixels in the JSON's 854x480 space (VID111/VID92 are resized from 1920x1080).
Output: dets/<run>/VIDxx.npz with frame (int32), xyxy (float32 Nx4), conf (float32), cls (int8),
plus VIDxx.json metadata. Existing outputs are skipped, so the job can be resumed.

Usage: python cache_dets.py <weights> <imgsz> [--conf 0.01] [--videos VID01,VID06]
"""
import argparse, hashlib, json, os, queue, sys, threading, time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
ROOT = paths.DATA / "Testing"

BATCH = 32


def reader(mp4, W, H, q):
    cap = cv2.VideoCapture(str(mp4))
    idx, frames, idxs = 0, [], []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if (fr.shape[1], fr.shape[0]) != (W, H):
            fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
        frames.append(fr); idxs.append(idx)
        if len(frames) == BATCH:
            q.put((frames, idxs)); frames, idxs = [], []
        idx += 1
    if frames:
        q.put((frames, idxs))
    cap.release()
    q.put(None)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights"); ap.add_argument("imgsz", type=int)
    ap.add_argument("--conf", type=float, default=0.01)
    ap.add_argument("--iou", type=float, default=paths.DET_NMS_IOU)  # pipeline NMS (step 24: 0.3; CACHE01-12 used 0.7)
    ap.add_argument("--videos", default="")
    ap.add_argument("--out", required=True, help="cache folder name under experiments/cache/, e.g. CACHE01_test-dets_DET04")
    a = ap.parse_args()

    out_dir = paths.CACHE / a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(a.weights)
    wmd5 = md5(a.weights)
    vids = sorted(p for p in ROOT.iterdir() if p.is_dir() and p.name.startswith("VID"))
    if a.videos:
        vids = [v for v in vids if v.name in a.videos.split(",")]

    for vdir in vids:
        name = vdir.name
        out = out_dir / f"{name}.npz"
        if out.exists():
            print(f"{name}: exists, skipping", flush=True)
            continue
        meta = json.load(open(vdir / f"{name}.json"))["video"]
        W, H = meta["width"], meta["height"]
        mp4 = vdir / f"{name}.mp4"
        cap = cv2.VideoCapture(str(mp4))
        n_total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        src_size = f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
        cap.release()

        q = queue.Queue(maxsize=8)
        threading.Thread(target=reader, args=(mp4, W, H, q), daemon=True).start()
        F, B, C, K = [], [], [], []
        n_done, t0 = 0, time.time()
        while (item := q.get()) is not None:
            frames, idxs = item
            for fi, r in zip(idxs, model.predict(frames, imgsz=a.imgsz, conf=a.conf, iou=a.iou,
                                                 half=True, verbose=False, device=0)):
                bx = r.boxes
                n = len(bx)
                if n:
                    F.append(np.full(n, fi, np.int32))
                    B.append(bx.xyxy.cpu().numpy().astype(np.float32))
                    C.append(bx.conf.cpu().numpy().astype(np.float32))
                    K.append(bx.cls.cpu().numpy().astype(np.int8))
            n_done += len(frames)
            if n_done % (BATCH * 300) == 0:
                el = time.time() - t0
                print(f"  {name}: {n_done}/{n_total} frames  {n_done / el:.0f} fps  "
                      f"eta {(n_total - n_done) / (n_done / el) / 60:.1f} min", flush=True)

        if n_done == 0 or n_done != n_total:
            raise RuntimeError(f"{name}: decoded {n_done}/{n_total} frames; refusing an incomplete cache")
        cat = lambda xs, shape, dt: np.concatenate(xs) if xs else np.zeros(shape, dt)
        tmp = out_dir / f"{name}.tmp.npz"
        np.savez_compressed(tmp, frame=cat(F, (0,), np.int32), xyxy=cat(B, (0, 4), np.float32),
                            conf=cat(C, (0,), np.float32), cls=cat(K, (0,), np.int8))
        os.replace(tmp, out)  # only a complete file ever appears under the final name
        el = time.time() - t0
        info = dict(video=name, weights=a.weights, weights_md5=wmd5, imgsz=a.imgsz, conf=a.conf, iou=a.iou,
                    half=True, frames_decoded=n_done, frames_reported=n_total, fps=fps, source_size=src_size,
                    coord_space=f"{W}x{H} xyxy pixels", n_dets=int(sum(map(len, F))), seconds=round(el, 1))
        json.dump(info, open(out_dir / f"{name}.json", "w"), indent=1)
        print(f"{name}: {n_done} frames, {info['n_dets']} dets, {el / 60:.1f} min ({n_done / el:.0f} fps)", flush=True)


if __name__ == "__main__":
    main()
