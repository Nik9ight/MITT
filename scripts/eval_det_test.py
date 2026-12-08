"""Evaluate the detector on the TEST split's annotated frames.

Test ships mp4 only, so frames are decoded from video. VID111/VID92 are 1920x1080
while their JSON declares 854x480 -> resize so detections share the GT coordinate space.
This measures on the same split the paper reports DetA on.
"""
import json, glob, os, sys
import numpy as np, cv2
from ultralytics import YOLO

ROOT = "/home/imran/Desktop/Surgi_Track/data >/Testing"
TOOLS = ['grasper','bipolar','hook','scissors','clipper','irrigator','specimen-bag']


def iou_m(a, b):
    if len(a) == 0 or len(b) == 0: return np.zeros((len(a), len(b)))
    ax1, ay1, ax2, ay2 = a[:,0:1], a[:,1:2], a[:,2:3], a[:,3:4]
    bx1, by1, bx2, by2 = b[None,:,0], b[None,:,1], b[None,:,2], b[None,:,3]
    iw = np.clip(np.minimum(ax2,bx2)-np.maximum(ax1,bx1), 0, None)
    ih = np.clip(np.minimum(ay2,by2)-np.maximum(ay1,by1), 0, None)
    inter = iw*ih
    return inter/np.maximum((ax2-ax1)*(ay2-ay1)+(bx2-bx1)*(by2-by1)-inter, 1e-9)


def main(weights, imgsz):
    m = YOLO(weights)
    recs, best, cls, ngt = [], [], [], 0
    for vdir in sorted(glob.glob(os.path.join(ROOT, "VID*"))):
        n = os.path.basename(vdir)
        d = json.load(open(os.path.join(vdir, f"{n}.json")))
        W, H = d["video"]["width"], d["video"]["height"]
        anns = d["annotations"]
        want = {int(k) for k in anns}
        cap = cv2.VideoCapture(os.path.join(vdir, f"{n}.mp4"))
        idx, buf, keys = 0, [], []
        got = 0
        while True:
            ok, fr = cap.read()
            if not ok: break
            if idx in want:
                if (fr.shape[1], fr.shape[0]) != (W, H):
                    fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
                buf.append(fr); keys.append(idx)
                if len(buf) == 32:
                    got += flush(m, imgsz, buf, keys, anns, W, H, recs, best, cls)
                    buf, keys = [], []
            idx += 1
        if buf: got += flush(m, imgsz, buf, keys, anns, W, H, recs, best, cls)
        cap.release()
        ngt += got
        print(f"  {n}: {got} gt boxes over {len(want)} annotated frames", flush=True)

    best = np.array(best); cls = np.array(cls)
    recs.sort(key=lambda x: -x[0])
    tp = np.cumsum([r[1] for r in recs]); fp = np.cumsum([1-r[1] for r in recs])
    rec = tp/ngt; prec = tp/np.maximum(tp+fp, 1e-9)
    ap = sum((prec[rec>=t].max() if (rec>=t).any() else 0.0) for t in np.linspace(0,1,101))/101
    f1 = 2*prec*rec/np.maximum(prec+rec, 1e-9); b = int(np.argmax(f1))
    print(f"\nTEST  GT={ngt}  preds={len(recs)}")
    print(f"  class-agnostic AP50 = {ap:.4f}")
    print(f"  ceiling recall      = {rec[-1]:.4f}   (matched>=0.5: {100*(best>=0.5).mean():.1f}%)")
    print(f"  best-F1 op point    = P {prec[b]:.4f} / R {rec[b]:.4f} @conf {recs[b][0]:.3f}")
    print("  per-class miss(IoU<0.1): " + "  ".join(
        f"{TOOLS[c][:4]}={100*(best[cls==c]<0.1).mean():.0f}%" for c in range(7) if (cls==c).any()))


def flush(m, imgsz, buf, keys, anns, W, H, recs, best, cls):
    got = 0
    for fr, k, r in zip(buf, keys, m.predict(buf, imgsz=imgsz, conf=0.001, iou=0.7, verbose=False, device=0)):
        g, gc = [], []
        for o in anns[str(k)]:
            x, y, bw, bh = o["tool_bbox"]
            if bw <= 0 or bh <= 0: continue
            g.append([x*W, y*H, (x+bw)*W, (y+bh)*H]); gc.append(o["instrument"])
        g = np.array(g, dtype=float).reshape(-1, 4); got += len(g)
        pb = r.boxes.xyxy.cpu().numpy(); pc = r.boxes.conf.cpu().numpy()
        o_ = np.argsort(-pc); pb, pc = pb[o_], pc[o_]
        M = iou_m(pb, g); used = set()
        for j in range(len(pb)):
            hit = 0
            if M.shape[1]:
                for kk in np.argsort(-M[j]):
                    if M[j,kk] >= 0.5 and kk not in used: used.add(kk); hit = 1; break
            recs.append((pc[j], hit))
        for kk in range(len(g)):
            best.append(M[:,kk].max() if M.shape[0] else 0.0); cls.append(gc[kk])
    return got


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
