"""Compute SurgiTrack direction features for every cached test detection (25 fps, OOB frames dropped).

For each detection from dets.load_dets(run, vid, drop_oob=True): decode its frame (resized to 854x480 like the
detector input), cut the padded crop exactly as in training (crops.padded_crop + letterbox/stretch from the
estimator's config), run the direction estimator, and store the direction feature (float16, 256-d) and the
4 operator probabilities. Rows are in the SAME ORDER as load_dets returns, so feature i belongs to detection i.

Read-only on the dataset (mp4s opened with OpenCV); writes dirfeat/<det_run>/<est_run>/<VID>.npz + .json.
Usage: python cache_dirfeat.py [--est fsl_pad050_letterbox] [--dets yolo11m_640_remap] [--procs 4]
"""
import argparse, json, os, queue, threading, time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
ROOT = paths.DATA / "Testing"
VIDS = ["VID01", "VID06", "VID07", "VID111", "VID12", "VID25", "VID39", "VID92"]
W, H, BATCH = 854, 480, 256


def run(job):
    import sys
    import cv2, torch
    sys.path.insert(0, str(paths.SCRIPTS))
    from crops import box_geom, padded_crop
    from dets import load_dets
    from direction_model import DirectionEstimator
    from train_direction import MEAN, STD, letterbox

    vid, det_run, est_run, out_name = job
    out_dir = paths.CACHE / out_name
    out = out_dir / f"{vid}.npz"
    if out.exists():
        return vid, "exists, skipped"
    cfg = json.load(open(paths.DIR / est_run / "config.json"))
    model = DirectionEstimator(pretrained=False, geom=cfg.get("geom", False), attn=cfg.get("attn", "global")).cuda().eval()
    model.load_state_dict(torch.load(paths.DIR / est_run / "best.pt", map_location="cuda"))
    mean = torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1); std = torch.tensor(STD, device="cuda").view(1, 3, 1, 1)

    d = load_dets(det_run, vid, drop_oob=True)
    n = len(d["frame"])
    feats = np.zeros((n, 256), np.float16); probs = np.zeros((n, 4), np.float16)
    written = np.zeros(n, bool)
    order = np.argsort(d["frame"], kind="stable")
    starts = np.searchsorted(d["frame"][order], np.arange(d["n_frames"] + 1))

    q = queue.Queue(maxsize=64)

    def reader():
        cap = cv2.VideoCapture(str(ROOT / vid / f"{vid}.mp4")); f = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if starts[f + 1] > starts[f]:  # only frames that have detections
                if fr.shape[:2] != (H, W):
                    fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
                q.put((f, cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
            f += 1
        cap.release(); q.put(None)

    threading.Thread(target=reader, daemon=True).start()
    buf_x, buf_i, buf_c, buf_g, t0 = [], [], [], [], time.time()

    def flush():
        x = torch.from_numpy(np.stack(buf_x)).cuda().permute(0, 3, 1, 2).float().div_(255)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            logits, feat, _ = model((x - mean) / std, torch.tensor(buf_c, device="cuda"),
                                    torch.from_numpy(np.stack(buf_g)).cuda())
        idx = np.array(buf_i)
        feats[idx] = feat.float().cpu().numpy(); probs[idx] = torch.softmax(logits.float(), 1).cpu().numpy()
        written[idx] = True
        buf_x.clear(); buf_i.clear(); buf_c.clear(); buf_g.clear()

    while (item := q.get()) is not None:
        f, rgb = item
        for i in order[starts[f]:starts[f + 1]]:
            x1, y1, x2, y2 = d["xyxy"][i]
            bn = (x1 / W, y1 / H, (x2 - x1) / W, (y2 - y1) / H)
            c = padded_crop(rgb, bn, cfg["pad"])
            buf_g.append(box_geom(bn))
            c = letterbox(c) if cfg["resize"] == "letterbox" else cv2.resize(c, (224, 224), interpolation=cv2.INTER_AREA)
            buf_x.append(c); buf_i.append(i); buf_c.append(int(d["cls"][i]))
            if len(buf_x) == BATCH:
                flush()
    if buf_x:
        flush()
    if not written.all():
        raise RuntimeError(f"{vid}: computed features for {written.sum()}/{n} detections; refusing an incomplete cache")
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"{vid}.tmp.npz"
    np.savez_compressed(tmp, feat=feats, op_prob=probs, frame=d["frame"], conf=d["conf"])  # frame/conf: alignment check
    os.replace(tmp, out)
    el = time.time() - t0
    json.dump(dict(video=vid, det_run=det_run, est_run=est_run, n_dets=n, pad=cfg["pad"], resize=cfg["resize"],
                   drop_oob=True, seconds=round(el, 1)), open(out_dir / f"{vid}.json", "w"), indent=1)
    return vid, f"{n} dets in {el / 60:.1f} min ({n / el:.0f} crops/s)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--est", default=paths.DIR_RUN.name, help="direction estimator experiment under experiments/dir/")
    ap.add_argument("--dets", default=paths.CACHE_TEST_DETS.name, help="detection cache under experiments/cache/")
    ap.add_argument("--out", default=paths.CACHE_TEST_DIRFEAT.name, help="output cache folder under experiments/cache/")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.procs, mp_context=get_context("spawn")) as ex:
        for vid, msg in ex.map(run, [(v, a.dets, a.est, a.out) for v in VIDS]):
            print(f"{vid}: {msg}", flush=True)


if __name__ == "__main__":
    main()
