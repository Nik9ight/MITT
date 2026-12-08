"""Detector AP@0.5 on val challenge subsets (EXPERIMENT_PLAN v2 B1 screening, RESEARCH_LOG step 30). Val only.

Detections: a val cache (cache_val.py: conf >= 0.01, the pipeline's NMS 0.3, 854x480 pixels). GT: the val label JSONs via
labels.py (VID30 frames <-> VID31.json). Subset frames: subset_eval.subset_frames (a frame is in a subset when any GT box in it
carries the flag). Per class: detections of that class sorted by confidence, greedily matched to the highest-IoU unmatched GT
box of the class in the same frame (IoU >= 0.5); AP = area under the monotone precision envelope sampled at 101 recall points
(COCO / Ultralytics interpolation). mAP50 = mean over the classes with GT in the subset. Also class-agnostic AP50.
Usage: python det_subset_ap.py --val-cache CACHE18_val-dets-dirfeat_DET07-nms03-DIR02 [--subsets all clean smoke ...]
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
import labels  # noqa: E402
import subset_eval as se  # noqa: E402

W, H, N_CLS = 854.0, 480.0, 7
DEFAULT_SUBSETS = ["all", "clean", "smoke", "visual", "blur", "reflection", "fouled_lens", "trocar_view", "occlusion", "crowded"]


def _iou(b, B):
    tl = np.maximum(b[:2], B[:, :2]); br = np.minimum(b[2:], B[:, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=1)
    return inter / np.maximum((b[2] - b[0]) * (b[3] - b[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - inter, 1e-9)


def ap50(dets, gts):
    """dets: list of (frame, conf, box); gts: {frame: (n, 4) array}. Returns AP or None when there is no GT."""
    n_gt = sum(len(v) for v in gts.values())
    if n_gt == 0:
        return None
    used = {f: np.zeros(len(v), bool) for f, v in gts.items()}
    tp = []
    for f, _, b in sorted(dets, key=lambda d: -d[1]):
        g = gts.get(f)
        if g is None or not len(g):
            tp.append(0); continue
        iou = _iou(b, g); iou[used[f]] = -1
        k = int(np.argmax(iou))
        if iou[k] >= 0.5:
            used[f][k] = True; tp.append(1)
        else:
            tp.append(0)
    tp = np.array(tp, float)
    if not len(tp):
        return 0.0
    ctp = np.cumsum(tp); rec = ctp / n_gt; prec = ctp / np.arange(1, len(tp) + 1)
    mrec = np.concatenate([[0.0], rec, [1.0]]); mpre = np.concatenate([[1.0], prec, [0.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


def load(val_cache):
    """Per video: detections (t, conf, cls, box) and GT (t -> list of (cls, box)), t = 0-based sequence frame."""
    out = {}
    for vid in ("VID110", "VID30"):
        z = np.load(paths.CACHE / val_cache / f"{vid}.npz")
        ann = labels.load_labels(labels.DATA_ROOT / "Validation" / vid)["annotations"]
        gt = {}
        for t, orig in enumerate(z["orig_frame"]):
            for o in ann.get(str(int(orig)), []):
                x, y, w, h = o["tool_bbox"]
                if w > 0 and h > 0:
                    gt.setdefault(t, []).append((o["instrument"], np.array([x * W, y * H, (x + w) * W, (y + h) * H])))
        out[vid] = dict(frame=z["frame"], conf=z["conf"], cls=z["cls"].astype(int), xyxy=z["xyxy"].astype(np.float64), gt=gt)
    return out


def evaluate(val_cache, subsets=DEFAULT_SUBSETS):
    data = load(val_cache)
    res = {}
    for name in subsets:
        fr = se.subset_frames(name)  # 1-based sequence frames
        per_cls, agn_d, agn_g = {}, [], {}
        for c in range(N_CLS):
            dets, gts = [], {}
            for vid, d in data.items():
                keep = {t - 1 for t in fr[vid]}
                m = (d["cls"] == c) & np.isin(d["frame"], list(keep))
                dets += [((vid, int(t)), float(s), b) for t, s, b in zip(d["frame"][m], d["conf"][m], d["xyxy"][m])]
                for t in keep:
                    bs = [b for cc, b in d["gt"].get(t, []) if cc == c]
                    if bs:
                        gts[(vid, t)] = np.array(bs)
            a = ap50(dets, gts)
            if a is not None:
                per_cls[c] = a
        for vid, d in data.items():
            keep = {t - 1 for t in fr[vid]}
            m = np.isin(d["frame"], list(keep))
            agn_d += [((vid, int(t)), float(s), b) for t, s, b in zip(d["frame"][m], d["conf"][m], d["xyxy"][m])]
            for t in keep:
                if d["gt"].get(t):
                    agn_g[(vid, t)] = np.array([b for _, b in d["gt"][t]])
        res[name] = dict(n_frames=int(sum(len(v) for v in fr.values())), n_gt=int(sum(len(v) for v in agn_g.values())),
                         mAP50=float(np.mean(list(per_cls.values()))) * 100 if per_cls else None,
                         AP50_agnostic=(ap50(agn_d, agn_g) or 0.0) * 100,
                         per_class={str(k): v * 100 for k, v in per_cls.items()})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-cache", required=True)
    ap.add_argument("--subsets", nargs="*", default=DEFAULT_SUBSETS)
    ap.add_argument("--out", default=None, help="JSON output path")
    a = ap.parse_args()
    r = evaluate(a.val_cache, a.subsets)
    for k, v in r.items():
        print(f"{k:12s} frames {v['n_frames']:5d}  GT {v['n_gt']:5d}  mAP50 {v['mAP50'] if v['mAP50'] is None else round(v['mAP50'], 2)}"
              f"  AP50 class-agnostic {v['AP50_agnostic']:.2f}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(val_cache=a.val_cache, subsets=r), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
