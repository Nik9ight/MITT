"""Run a SORT-style IoU/Kalman tracker on GROUND-TRUTH detections.

Isolates association from detection: with a perfect detector, whatever HOTA we
lose is purely the association problem SurgiTrack targets. Gives the ceiling
that motion-only association can reach per perspective.
"""
import argparse, os, sys
import numpy as np
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
PERSPECTIVES = ["intraoperative", "intracorporeal", "visibility"]


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax1, ay1 = a[:, 0, None], a[:, 1, None]
    ax2, ay2 = ax1 + a[:, 2, None], ay1 + a[:, 3, None]
    bx1, by1 = b[None, :, 0], b[None, :, 1]
    bx2, by2 = bx1 + b[None, :, 2], by1 + b[None, :, 3]
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = iw * ih
    ua = a[:, 2, None] * a[:, 3, None] + b[None, :, 2] * b[None, :, 3] - inter
    return inter / np.maximum(ua, 1e-9)


class Track:
    __slots__ = ("box", "id", "miss", "vel")

    def __init__(self, box, tid):
        self.box, self.id, self.miss, self.vel = box.copy(), tid, 0, np.zeros(4)

    def predict(self):
        return self.box + self.vel

    def update(self, box):
        self.vel = 0.5 * self.vel + 0.5 * (box - self.box)
        self.box, self.miss = box.copy(), 0


def run_seq(dets_by_frame, n_frames, iou_thr, max_age):
    from scipy.optimize import linear_sum_assignment
    tracks, out, nid = [], [], 0
    for f in range(1, n_frames + 1):
        dets = dets_by_frame.get(f, np.zeros((0, 4)))
        preds = np.array([t.predict() for t in tracks]) if tracks else np.zeros((0, 4))
        matched, un_d = {}, set(range(len(dets)))
        if len(tracks) and len(dets):
            M = iou_matrix(preds, dets)
            ri, ci = linear_sum_assignment(-M)
            for r, c in zip(ri, ci):
                if M[r, c] >= iou_thr:
                    matched[r] = c
                    un_d.discard(c)
        for ti, t in enumerate(tracks):
            if ti in matched:
                t.update(dets[matched[ti]])
            else:
                t.miss += 1
        for c in sorted(un_d):
            nid += 1
            tracks.append(Track(dets[c], nid))
        tracks = [t for t in tracks if t.miss <= max_age]
        for t in tracks:
            if t.miss == 0:
                out.append((f, t.id, *t.box))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--max-age", type=int, default=30)
    ap.add_argument("--name", default="GTdet-SORT")
    ap.add_argument("--exp", default="TRK02_gtdet-sort")
    a = ap.parse_args()

    for p in PERSPECTIVES:
        bench = f"CholecTrack20-{p}-{a.split}"
        gt_root = paths.GT_MOT / bench
        dst = paths.track_exp(a.exp) / bench / a.name / "data"
        dst.mkdir(parents=True, exist_ok=True)
        for seq in sorted(q for q in gt_root.iterdir() if q.is_dir()):
            dbf, nf = defaultdict(list), 0
            for ln in open(seq / "gt" / "gt.txt"):
                v = ln.strip().split(",")
                f = int(v[0]); nf = max(nf, f)
                dbf[f].append([float(x) for x in v[2:6]])
            dbf = {k: np.array(v) for k, v in dbf.items()}
            rows = run_seq(dbf, nf, a.iou, a.max_age)
            with open(dst / f"{seq.name}.txt", "w") as fh:
                for r in rows:
                    fh.write("%d,%d,%.3f,%.3f,%.3f,%.3f,1,-1,-1,-1\n" % r)
        print(f"{p:16s} written -> {dst}")


if __name__ == "__main__":
    main()
