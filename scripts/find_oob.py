"""Find 'Out of Body' (OOB) anonymization frames in the test mp4s, frame-exact.

CholecTrack20 replaces out-of-body footage with ONE fixed pixelated "Out of Body" screen. It is
pixel-identical across videos (mean |diff| 0.00 at 854x480; ~0.6 for the 1920x1080 videos after resize).
So every frame is compared to that template; no learned threshold is involved. The template is cut from
VID39 frame 70000 (inside its 20-minute OOB tail) and saved to oob/template.png.

Read-only on the dataset. Writes oob/<VID>.json = {segments: [[first, last], ...] inclusive, n_frames, ...}.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
ROOT = paths.DATA / "Testing"
OUT = paths.OOB
SMALL = (107, 60)   # compare at 1/8 scale: fast, and the screen differs from real footage by tens of grey levels
THR = 3.0           # mean |diff| (grey levels) below which a frame IS the template


def small(f):
    f = cv2.resize(f, (854, 480), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), SMALL, interpolation=cv2.INTER_AREA).astype(np.float32)


def template():
    cap = cv2.VideoCapture(str(ROOT / "VID39" / "VID39.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 70000)
    ok, f = cap.read()
    assert ok
    return f


def scan(args):
    vid, tmpl = args
    cap = cv2.VideoCapture(str(ROOT / vid / f"{vid}.mp4"))
    d = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        d.append(float(np.abs(small(f) - tmpl).mean()))
    d = np.array(d)
    m = d < THR
    edges = np.flatnonzero(np.diff(np.r_[0, m.astype(np.int8), 0]))
    segs = [[int(a), int(b) - 1] for a, b in zip(edges[::2], edges[1::2])]
    near = int(((d >= THR) & (d < 3 * THR)).sum())   # ambiguity check: should be ~0
    return vid, len(d), segs, near, float(d[m].max()) if m.any() else None, float(d[~m].min())


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    full = template()
    cv2.imwrite(str(OUT / "template.png"), full)
    tmpl = small(full)
    vids = sorted(p.name for p in ROOT.iterdir() if p.name.startswith("VID"))
    with ProcessPoolExecutor(8) as ex:
        for vid, n, segs, near, max_in, min_out in ex.map(scan, [(v, tmpl) for v in vids]):
            json.dump(dict(video=vid, n_frames=n, method="template mean|diff| < %.1f at %dx%d" % (THR, *SMALL),
                           segments=segs), open(OUT / f"{vid}.json", "w"))
            print(f"{vid}: {n} frames, {len(segs)} segments, {sum(b - a + 1 for a, b in segs)} OOB frames | "
                  f"max diff inside {max_in:.2f}, min diff outside {min_out:.2f}, ambiguous {near}", flush=True)
