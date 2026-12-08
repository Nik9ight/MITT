"""Camera-motion warps between consecutive val sequence frames, for HBGM's A1 CMC (EXPERIMENT_PLAN v2 §9, RESEARCH_LOG step 27).

Per sequence frame t >= 1: a warp mapping frame t-1 pixel coordinates to frame t (854x480 space), estimated at 0.5x resolution with
detected tools and specular highlights masked out:
  sparse - BoT-SORT's sparseOptFlow: GFTT corners (1000, quality 0.01, min distance 1, block 3) on frame t-1, pyramidal LK to t,
           cv2.estimateAffinePartial2D with RANSAC (4-DoF similarity). Stored with its RANSAC inlier ratio.
  ecc    - cv2.findTransformECC, MOTION_EUCLIDEAN, 100 iterations / eps 1e-5, masked. Stored with a converged flag.
Mask = union over frames t-1 and t of the cached detections with conf >= 0.1 (CACHE18, the pipeline's val cache) and of the
pixels with HSV V > 0.95. Reads the val PNGs read-only.

Output: experiments/cache/<name>/<VID>.npz with sparse (n,2,3), sparse_inlier (n,), ecc (n,2,3), ecc_ok (n,), orig_frame (n,).
Usage: python cache_cmc.py --name CACHE22_val-cmc-masked
"""
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

SCALE = 0.5
MASK_CONF = 0.1
SPEC_V = 0.95
EYE = np.array([[1.0, 0, 0], [0, 1.0, 0]])


def mask_for(shape, boxes, hsv_v):
    m = np.full(shape, 255, np.uint8)
    for x1, y1, x2, y2 in boxes:
        m[max(int(y1 * SCALE), 0):int(np.ceil(y2 * SCALE)), max(int(x1 * SCALE), 0):int(np.ceil(x2 * SCALE))] = 0
    m[hsv_v > SPEC_V * 255] = 0
    return m


def load(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert img is not None and img.shape[:2] == (480, 854), path
    small = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 2]


def to_full(W):
    W = W.astype(np.float64).copy()
    W[:, 2] /= SCALE
    return W


def sparse(prev, cur, mask):
    pts = cv2.goodFeaturesToTrack(prev, mask=mask, maxCorners=1000, qualityLevel=0.01, minDistance=1, blockSize=3,
                                  useHarrisDetector=False, k=0.04)
    if pts is None or len(pts) < 4:
        return EYE.copy(), 0.0
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None)
    ok = st.ravel() == 1
    if ok.sum() < 4:
        return EYE.copy(), 0.0
    W, inl = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC)
    if W is None:
        return EYE.copy(), 0.0
    return to_full(W), float(inl.sum()) / len(pts)


def ecc(prev, cur, mask):
    # template = cur, input = prev: W maps cur -> prev coordinates; invert to prev -> cur
    W = np.eye(2, 3, dtype=np.float32)
    try:
        _, W = cv2.findTransformECC(cur, prev, W, cv2.MOTION_EUCLIDEAN,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), mask, 1)
    except cv2.error:
        return EYE.copy(), False
    return to_full(cv2.invertAffineTransform(W)), True


def run(job):
    vid, cache_val, out_dir = job
    z = np.load(paths.CACHE / cache_val / f"{vid}.npz")
    orig, fr, xyxy, conf = z["orig_frame"], z["frame"], z["xyxy"], z["conf"]
    n = len(orig)
    frames_dir = paths.DATA / "Validation" / vid / "Frames"
    res = dict(sparse=np.tile(EYE, (n, 1, 1)), sparse_inlier=np.zeros(n), ecc=np.tile(EYE, (n, 1, 1)), ecc_ok=np.zeros(n, bool))
    boxes = lambda t: xyxy[(fr == t) & (conf >= MASK_CONF)]
    t0 = time.time()
    g_prev, v_prev = load(frames_dir / f"{int(orig[0]):06d}.png")
    for t in range(1, n):
        g, v = load(frames_dir / f"{int(orig[t]):06d}.png")
        m = cv2.bitwise_and(mask_for(g.shape, boxes(t - 1), v_prev), mask_for(g.shape, boxes(t), v))
        res["sparse"][t], res["sparse_inlier"][t] = sparse(g_prev, g, m)
        res["ecc"][t], res["ecc_ok"][t] = ecc(g_prev, g, m)
        g_prev, v_prev = g, v
    np.savez_compressed(out_dir / f"{vid}.npz", orig_frame=orig, **res)
    dt = time.time() - t0
    return vid, n, dt, float(np.median(res["sparse_inlier"][1:])), float(res["ecc_ok"][1:].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="cache folder under experiments/cache/, e.g. CACHE22_val-cmc-masked")
    ap.add_argument("--val-cache", default=paths.CACHE_VAL.name, help="val detections used for the tool mask")
    a = ap.parse_args()
    out = paths.CACHE / a.name
    out.mkdir(parents=True, exist_ok=False)
    vids = ["VID110", "VID30"]
    stats = {}
    with ProcessPoolExecutor(len(vids)) as ex:
        for vid, n, dt, med_inl, ecc_ok in ex.map(run, [(v, a.val_cache, out) for v in vids]):
            stats[vid] = dict(n_frames=n, seconds=round(dt, 1), ms_per_frame=round(1000 * dt / max(n - 1, 1), 2),
                              sparse_median_inlier=round(med_inl, 3), ecc_converged=round(ecc_ok, 3))
            print(vid, stats[vid], flush=True)
    json.dump(dict(val_cache=a.val_cache, scale=SCALE, mask_conf=MASK_CONF, spec_v=SPEC_V, stats=stats),
              open(out / "meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
