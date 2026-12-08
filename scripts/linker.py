"""Appearance-free long-gap linker (EXPERIMENT_PLAN v2 A5b, RESEARCH_LOG step 28).

Question: inside one intraoperative ID, a tool's segment ends and the next segment starts > 30 s later. Same intracorporeal
identity (the tool stayed in the body, out of view) or not (it was withdrawn)? S0's S2 never re-joins gaps > 30 s.

Features of the junction (times in seconds, boxes xyxy in the 854x480 pixel space, normalised by W / H):
  exit box (cx, cy, w, h), entry box (cx, cy, w, h); distance of each box to the nearest image border + one-hot of that border
  (left, right, top, bottom) + "same border" flag; velocity of the box centre over the last 3 s before the exit and the first
  3 s after the entry; log gap; class one-hot (7).
Model: logistic regression (standardised features, L2), C chosen by leave-one-video-out log loss on TRAIN GT only; refit on all.

Usage: python linker.py --out experiments/track/TRK25_planA5b_linker_valsel/linker.json
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels  # noqa: E402

W_IMG, H_IMG = 854.0, 480.0
MIN_GAP = 30.0   # seconds: S2's window; the linker decides only longer gaps
VEL_SEC = 3.0
N_CLS = 7
C_GRID = [0.01, 0.1, 1.0, 10.0]
FEATURES = (["ex_cx", "ex_cy", "ex_w", "ex_h", "en_cx", "en_cy", "en_w", "en_h", "ex_bd", "ex_L", "ex_R", "ex_T", "ex_B",
             "en_bd", "en_L", "en_R", "en_T", "en_B", "same_border", "ex_vx", "ex_vy", "en_vx", "en_vy", "log_gap"]
            + [f"cls{c}" for c in range(N_CLS)])


def _geom(b):
    cx, cy = (b[0] + b[2]) / 2 / W_IMG, (b[1] + b[3]) / 2 / H_IMG
    w, h = (b[2] - b[0]) / W_IMG, (b[3] - b[1]) / H_IMG
    d = np.array([b[0] / W_IMG, 1 - b[2] / W_IMG, b[1] / H_IMG, 1 - b[3] / H_IMG])  # left, right, top, bottom
    k = int(np.argmin(d))
    return [cx, cy, w, h], float(d[k]), k


def _vel(t, b):
    if len(t) < 2 or t[-1] - t[0] <= 0:
        return [0.0, 0.0]
    c = np.stack([(b[:, 0] + b[:, 2]) / 2 / W_IMG, (b[:, 1] + b[:, 3]) / 2 / H_IMG], 1)
    return list((c[-1] - c[0]) / (t[-1] - t[0]))


def junction_features(t_exit, b_exit, t_entry, b_entry, cls):
    """t_*: seconds (sorted), b_*: (n, 4) xyxy pixels of the segment before the gap (exit) and after it (entry)."""
    t_exit, b_exit, t_entry, b_entry = map(np.asarray, (t_exit, b_exit, t_entry, b_entry))
    ge, de, ke = _geom(b_exit[-1]); gn, dn, kn = _geom(b_entry[0])
    me = t_exit >= t_exit[-1] - VEL_SEC; mn = t_entry <= t_entry[0] + VEL_SEC
    oh = lambda k, n: [1.0 if i == k else 0.0 for i in range(n)]
    gap = float(t_entry[0] - t_exit[-1])
    return np.array(ge + gn + [de] + oh(ke, 4) + [dn] + oh(kn, 4) + [float(ke == kn)] + _vel(t_exit[me], b_exit[me])
                    + _vel(t_entry[mn], b_entry[mn]) + [np.log(max(gap, 1e-3))] + oh(int(cls), N_CLS))


def gt_pairs(split="Training"):
    """Consecutive visibility tracks inside one intraop ID with gap > MIN_GAP, from GT. Returns X, y, video index."""
    X, y, g = [], [], []
    for vi, vd in enumerate(labels.videos(labels.DATA_ROOT / split)):
        tr = {}
        for fr, objs in labels.load_labels(vd)["annotations"].items():
            for o in objs:
                x, yy, w, h = o["tool_bbox"]
                if w <= 0 or h <= 0:
                    continue  # the [-1,-1,-1,-1] sentinel (RESEARCH_LOG §1.6)
                d = tr.setdefault(o["visibility_track"], dict(t=[], b=[], icorp=o["intracorporeal_track"],
                                                              iop=o["intraoperative_track"], cls=o["instrument"]))
                d["t"].append(int(fr) / 25.0)
                d["b"].append([x * W_IMG, yy * H_IMG, (x + w) * W_IMG, (yy + h) * H_IMG])
        by = defaultdict(list)
        for d in tr.values():
            o = np.argsort(d["t"]); d["t"] = np.array(d["t"])[o]; d["b"] = np.array(d["b"])[o]
            by[d["iop"]].append(d)
        for ds in by.values():
            ds.sort(key=lambda d: d["t"][0])
            for a, b in zip(ds, ds[1:]):
                if b["t"][0] - a["t"][-1] > MIN_GAP:
                    X.append(junction_features(a["t"], a["b"], b["t"], b["b"], a["cls"]))
                    y.append(int(a["icorp"] == b["icorp"])); g.append(vi)
    return np.array(X), np.array(y), np.array(g)


def fit(X, y, C):
    from sklearn.linear_model import LogisticRegression
    mu, sd = X.mean(0), X.std(0); sd[sd < 1e-9] = 1.0
    m = LogisticRegression(C=C, max_iter=5000).fit((X - mu) / sd, y)
    return dict(mu=mu.tolist(), sd=sd.tolist(), coef=m.coef_[0].tolist(), intercept=float(m.intercept_[0]), C=C)


def predict(model, X):
    z = (np.atleast_2d(X) - np.array(model["mu"])) / np.array(model["sd"]) @ np.array(model["coef"]) + model["intercept"]
    return 1 / (1 + np.exp(-z))


def main():
    from sklearn.metrics import log_loss, roc_auc_score
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    X, y, g = gt_pairs("Training")
    cv = {}
    for C in C_GRID:
        p = np.zeros(len(y))
        for v in np.unique(g):
            tr = g != v
            p[~tr] = predict(fit(X[tr], y[tr], C), X[~tr])
        cv[C] = dict(log_loss=float(log_loss(y, p)), auc=float(roc_auc_score(y, p)), acc=float(np.mean((p >= 0.5) == y)))
        print(f"C {C:<5} LOVO log loss {cv[C]['log_loss']:.4f}  AUC {cv[C]['auc']:.3f}  acc@0.5 {cv[C]['acc']:.3f}")
    best = min(C_GRID, key=lambda C: (cv[C]["log_loss"], C))
    model = fit(X, y, best)
    base = float(log_loss(y, np.full(len(y), y.mean())))
    model.update(features=FEATURES, min_gap=MIN_GAP, vel_sec=VEL_SEC, n_pairs=int(len(y)), n_pos=int(y.sum()),
                 lovo={str(k): v for k, v in cv.items()}, lovo_base_rate_log_loss=base, chosen_C=best)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(model, open(a.out, "w"), indent=1)
    print(f"pairs {len(y)} (pos {y.sum()}); base-rate log loss {base:.4f}; chosen C {best} -> {a.out}")
    top = np.argsort(-np.abs(model["coef"]))[:8]
    print("largest standardised coefficients:", ", ".join(f"{FEATURES[i]} {model['coef'][i]:+.2f}" for i in top))


if __name__ == "__main__":
    main()
