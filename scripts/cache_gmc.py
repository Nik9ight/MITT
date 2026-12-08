"""Precompute BoT-SORT's global motion compensation (camera motion) for every test frame.

Uses the OFFICIAL BoT-SORT GMC class (ref/BoT-SORT/tracker/gmc.py, method sparseOptFlow, downscale 2).
sparseOptFlow ignores detections, so the per-frame 2x3 warps can be computed once and replayed. This mirrors
the official repo's own 'file' CMC mode, which replays precomputed warps for MOT17/MOT20.

Frames are resized to the JSON's 854x480 first (VID111/VID92 are 1920x1080) so the warps live in the same
coordinate space as the cached detections. Read-only on the dataset; writes gmc/<VID>.npy (N, 2, 3) float32.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
ROOT = Path("/home/imran/Desktop/Surgi_Track/data >/Testing")
OUT = paths.GMC
sys.path.insert(0, str(paths.BOTSORT))


def run(vid):
    from tracker.gmc import GMC
    gmc = GMC(method="sparseOptFlow", downscale=2)
    cap = cv2.VideoCapture(str(ROOT / vid / f"{vid}.mp4"))
    H, failed = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if (f.shape[1], f.shape[0]) != (854, 480):
            f = cv2.resize(f, (854, 480), interpolation=cv2.INTER_AREA)
        try:
            h = gmc.apply(f)
        except Exception:  # e.g. no keypoints at all (uniform frame); identity = "no camera motion"
            h = None
        if h is None:
            failed += 1
            h = np.eye(2, 3)
            gmc.prevFrame = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (427, 240))
            gmc.prevKeyPoints = cv2.goodFeaturesToTrack(gmc.prevFrame, mask=None, **gmc.feature_params)
        H.append(np.asarray(h, np.float32))
    H = np.stack(H)
    np.save(OUT / f"{vid}.npy", H)
    return vid, len(H), failed, float(np.abs(H[:, :, 2]).mean())


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    vids = sorted(p.name for p in ROOT.iterdir() if p.name.startswith("VID"))
    with ProcessPoolExecutor(8) as ex:
        for vid, n, failed, shift in ex.map(run, vids):
            print(f"{vid}: {n} warps, {failed} identity fallbacks, mean |translation| {shift:.2f}px", flush=True)
