"""Error analysis of HBGM intraoperative identities on test (a given config, default = protocol A).

Re-runs the tracker (identical logic; hbgm.hist_j only records which detection each output row came from), matches
output rows to GT on annotated frames (Hungarian on IoU, >= 0.5, like CLEAR/Identity), then measures:
  1. Re-entry recovery: every GT event where a tool's visibility ID changes but its intraoperative ID stays the same
     (it left the camera view or the body and came back). Success = our intraop ID is the same on both sides.
     Broken down by absence length, class, and OOCV (intracorp ID kept) vs OOB (intracorp ID changed) re-entry.
  2. Continuity inside one GT visibility segment (consecutive annotated frames, same GT vis ID).
  3. For failed re-entries: why (direction distance vs rec_thresh, detector class flip, low first-detection conf,
     ID taken from / given to another tool).
  4. Box mass: matched GT boxes not carried by their GT ID's dominant predicted ID, and spurious predicted IDs.
Writes analysis/errors_<name>.json. Read-only on the dataset (JSON labels only).
"""
import argparse, json, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from hbgm import HBGM, iou_matrix  # noqa: E402
from run_hbgm import TEST_VIDS, VAL_VIDS, load_seq  # noqa: E402
from labels import load_labels  # noqa: E402

ROOT = paths.DATA / "Testing"
TOOLS = ["grasper", "bipolar", "hook", "scissors", "clipper", "irrigator", "specbag"]


def run_video(job):
    vid, params, split = job
    s = load_seq(split, vid)
    s["feat"] /= np.maximum(np.linalg.norm(s["feat"], axis=1, keepdims=True), 1e-9)
    order = np.argsort(s["frame"], kind="stable")
    st = np.searchsorted(s["frame"][order], np.arange(s["n"] + 1))
    tr = HBGM(s["fps"], **params)
    gidx = []
    for t in range(s["n"]):
        i = order[st[t]:st[t + 1]]
        n0 = len(tr.hist_j)
        tr.step(t, s["xyxy"][i].astype(np.float64), s["conf"][i], s["cls"][i], s["feat"][i])
        gidx.extend(int(i[j]) for j in tr.hist_j[n0:])
    rows = tr.outputs(s["fps"])                       # history rows first, then interpolated rows
    det = np.full(len(rows), -1); det[:len(gidx)] = gidx
    n_out = sum(int(r[0]) in s["to_eval"] for r in rows)

    if split == "test":   # sequence frame = mp4 frame index = annotation key
        anns = json.load(open(ROOT / vid / f"{vid}.json"))["annotations"]
        seq_of = {int(k): int(k) for k in anns}
    else:                 # val: sequence = annotated 1 fps frames in order; corrected labels (VID30 <- VID31.json)
        anns = load_labels(paths.DATA / "Validation" / vid)["annotations"]
        seq_of = {k: i for i, k in enumerate(sorted(int(x) for x in anns))}
    byf = defaultdict(list)
    for k, r in enumerate(rows):
        byf[int(r[0])].append(k)
    recs = []  # one per GT box: (frame, gt_iop, gt_icorp, gt_vis, cls, pred_iop or -1, pred_row or -1)
    for key in sorted(anns, key=int):
        f = seq_of[int(key)]
        gt = [o for o in anns[key] if o["tool_bbox"][2] > 0]
        gb = np.array([[o["tool_bbox"][0] * 854, o["tool_bbox"][1] * 480, (o["tool_bbox"][0] + o["tool_bbox"][2]) * 854,
                        (o["tool_bbox"][1] + o["tool_bbox"][3]) * 480] for o in gt]).reshape(-1, 4)
        pk = byf.get(f, [])
        pb = rows[pk, 4:8] if pk else np.zeros((0, 4))
        M = iou_matrix(gb, pb); match = {}
        if M.size:
            r_, c_ = linear_sum_assignment(-M)
            match = {a: pk[b] for a, b in zip(r_, c_) if M[a, b] >= 0.5}
        for a, o in enumerate(gt):
            k = match.get(a, -1)
            recs.append((f, o["intraoperative_track"], o["intracorporeal_track"], o["visibility_track"], o["instrument"],
                         int(rows[k, 3]) if k >= 0 else -1, k))
    matched_rows = {r[6] for r in recs if r[6] >= 0}
    return dict(vid=vid, fps=s["fps"], rows=rows, det=det, recs=recs, matched_rows=matched_rows, n_out=n_out,
                cls=s["cls"], conf=s["conf"], feat=s["feat"])


def class_table(R, params):
    """Per GT class: where its matched boxes went (dominant / other predicted intraop IDs, overflow IDs, other-class IDs)."""
    cap = params.get("iop_bank")
    dom, oth, unm, n_gt, over, main_, xcls = (Counter() for _ in range(7))
    pred_ids = Counter()
    for r in R:
        rows, det = r["rows"], r["det"]
        idcls = {}
        for k, row in enumerate(rows):
            if det[k] >= 0 and int(row[3]) not in idcls:
                idcls[int(row[3])] = int(r["cls"][det[k]])
        ann = {x[0] for x in r["recs"]}
        for i in {int(row[3]) for row in rows if int(row[0]) in ann}:
            pred_ids[idcls.get(i, -1)] += 1
        by_cls = defaultdict(list)
        for i in sorted(idcls):
            by_cls[idcls[i]].append(i)
        overflow = {i for c, l in by_cls.items() for i in l[cap[c]:]} if cap else set()
        by = defaultdict(list)
        for x in r["recs"]:
            by[x[1]].append(x)
        for g, xs in by.items():
            c = xs[0][4]; n_gt[c] += 1
            m = [x for x in xs if x[5] >= 0]; unm[c] += len(xs) - len(m)
            if m:
                d = Counter(x[5] for x in m).most_common(1)[0][0]
                dom[c] += sum(x[5] == d for x in m); oth[c] += sum(x[5] != d for x in m)
            for x in m:
                (over if x[5] in overflow else main_)[c] += 1
                xcls[c] += idcls.get(x[5]) != c
    out = {}
    for c in range(7):
        tot = dom[c] + oth[c] + unm[c]
        if tot:
            nm = over[c] + main_[c]
            out[TOOLS[c]] = dict(gt_ids=n_gt[c], pred_ids=pred_ids[c], boxes=tot, dominant=dom[c] / tot, other=oth[c] / tot,
                                 unmatched=unm[c] / tot, on_overflow=over[c] / max(nm, 1), other_class=xcls[c] / max(nm, 1))
    return out


def analyse(R, params):
    rec_thresh, new_thresh = params["rec_thresh"], params["new_thresh"]
    reentry, cont, failures = [], [], []
    mass_dom = mass_other = mass_unmatched = 0
    spurious_ids = spurious_boxes = total_pred_ids = 0
    for r in R:
        fps, rows, det, recs = r["fps"], r["rows"], r["det"], r["recs"]
        by_gt = defaultdict(list)
        for x in recs:
            by_gt[x[1]].append(x)
        pred_first = {}  # first frame each predicted intraop id appears (any row, 25 fps)
        for row in rows[np.argsort(rows[:, 0])]:
            pred_first.setdefault(int(row[3]), int(row[0]))
        pred_gt = defaultdict(Counter)  # predicted intraop id -> GT intraop ids it covers (matched annotated boxes)
        for x in recs:
            if x[5] >= 0:
                pred_gt[x[5]][x[1]] += 1
        for g, xs in by_gt.items():
            xs.sort()
            m = [x for x in xs if x[5] >= 0]
            mass_unmatched += len(xs) - len(m)
            if m:
                dom = Counter(x[5] for x in m).most_common(1)[0][0]
                mass_dom += sum(x[5] == dom for x in m); mass_other += sum(x[5] != dom for x in m)
            for a, b in zip(xs[:-1], xs[1:]):
                if a[5] < 0 or b[5] < 0:
                    continue
                gap = (b[0] - a[0]) / fps
                if a[3] == b[3]:
                    cont.append(a[5] == b[5])
                    continue
                kind = "OOB (left body)" if a[2] != b[2] else "OOCV (left view)"
                ok = a[5] == b[5]
                reentry.append(dict(ok=ok, gap=gap, cls=a[4], kind=kind))
                if ok:
                    continue
                # diagnose: features/class/conf of the detections on both sides of the gap
                da, db = r["det"][a[6]], r["det"][b[6]]
                why = []
                if da >= 0 and db >= 0:
                    d = 1 - float(r["feat"][da] @ r["feat"][db])
                    if r["cls"][db] != r["cls"][da]:
                        why.append("detector class differs across the gap")
                    if d >= rec_thresh:
                        why.append(f"direction distance {d:.2f} >= rec_thresh")
                else:
                    d = np.nan
                    why.append("interpolated box at the boundary")
                if pred_first.get(b[5], b[0]) > a[0]:
                    why.append("new predicted ID created during the absence")
                else:
                    dom_gt = pred_gt[b[5]].most_common(1)[0][0]
                    why.append("re-used an older fragment of the same tool" if dom_gt == g
                               else "took another tool's predicted ID (swap)")
                failures.append(dict(gap=gap, cls=a[4], kind=kind, dir_dist=d, why=why))
        ids = defaultdict(lambda: [0, 0])
        ann_frames = {x[0] for x in recs}
        for k, row in enumerate(rows):
            if int(row[0]) not in ann_frames:
                continue  # score only rows on annotated frames, where GT exists
            ids[int(row[3])][0] += 1; ids[int(row[3])][1] += k in r["matched_rows"]
        total_pred_ids += len(ids)
        for n, mt in ids.values():
            if mt < 0.5 * n:
                spurious_ids += 1; spurious_boxes += n
    return reentry, cont, failures, dict(dominant=mass_dom, other=mass_other, unmatched=mass_unmatched,
                                         spurious_ids=spurious_ids, spurious_rows=spurious_boxes, pred_ids=total_pred_ids)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="A")
    ap.add_argument("--grid", default=paths.GRID_ROOT.name, help="tracking experiment holding the grid results")
    ap.add_argument("--out", default="ANA01_errors_TRK07-A", help="analysis folder name under experiments/analysis/")
    ap.add_argument("--split", choices=["test", "val"], default="test", help="analyse on val to avoid design use of test")
    a = ap.parse_args()
    G = paths.track_exp(a.grid)
    prot = json.load(open(G / "results" / "protocols.json"))
    name = prot[a.config]
    res_json = json.load(open(G / "results" / a.split / f"{name}.json"))
    params = res_json["params"]
    vids = TEST_VIDS if a.split == "test" else VAL_VIDS
    with ProcessPoolExecutor(8) as ex:
        R = list(ex.map(run_video, [(v, params, a.split) for v in vids]))
    n_out = sum(r["n_out"] for r in R)
    expect = res_json["n_dets"]
    print(f"config {a.config} = {name}\nreproduction check: {n_out} output boxes on annotated frames (grid run: {expect}) "
          f"-> {'OK' if n_out == expect else 'MISMATCH'}")
    reentry, cont, failures, mass = analyse(R, params)

    print(f"\n1. Continuity within a GT visibility segment (consecutive annotated frames): "
          f"{np.mean(cont) * 100:.1f}% keep the intraop ID ({len(cont)} pairs)")
    E = reentry
    print(f"\n2. Re-entries (GT vis ID changes, intraop ID kept), both sides detected: {len(E)}; "
          f"recovered (same predicted intraop ID): {np.mean([e['ok'] for e in E]) * 100:.1f}%")
    for kind in ("OOCV (left view)", "OOB (left body)"):
        e = [x for x in E if x["kind"] == kind]
        if e:
            print(f"   {kind:17s} n={len(e):4d} recovered {np.mean([x['ok'] for x in e]) * 100:5.1f}%")
    for lo, hi in ((0, 5), (5, 30), (30, 120), (120, 600), (600, 1e9)):
        e = [x for x in E if lo <= x["gap"] < hi]
        if e:
            print(f"   absence {lo:>4}-{hi if hi < 1e9 else 'inf':>4}s n={len(e):4d} recovered {np.mean([x['ok'] for x in e]) * 100:5.1f}%")
    for c in range(7):
        e = [x for x in E if x["cls"] == c]
        if e:
            print(f"   {TOOLS[c]:9s} n={len(e):4d} recovered {np.mean([x['ok'] for x in e]) * 100:5.1f}%")
    F = failures
    print(f"\n3. Failed re-entries: {len(F)}. Reasons (a failure can have several):")
    for why, n in Counter(w if not w.startswith("direction distance") else "direction distance >= rec_thresh"
                          for f in F for w in f["why"]).most_common():
        print(f"   {n:4d}  {why}")
    dd = np.array([f["dir_dist"] for f in F if np.isfinite(f["dir_dist"])])
    if len(dd):
        print(f"   direction distance across failed gaps: median {np.median(dd):.2f}, "
              f"share < rec_thresh ({params['rec_thresh']}): {(dd < params['rec_thresh']).mean() * 100:.0f}%")
    tot = mass["dominant"] + mass["other"] + mass["unmatched"]
    print(f"\n4. GT box mass ({tot} boxes): carried by the GT ID's dominant predicted ID {mass['dominant'] / tot * 100:.1f}% | "
          f"other predicted IDs {mass['other'] / tot * 100:.1f}% | unmatched {mass['unmatched'] / tot * 100:.1f}%")
    print(f"   predicted intraop IDs {mass['pred_ids']} (GT {'70' if a.split == 'test' else '18'}); spurious (<50% of rows matched): {mass['spurious_ids']} "
          f"IDs, {mass['spurious_rows']} rows")
    ct = class_table(R, params)
    print(f"\n5. Per GT class ({a.split}):  GT IDs | pred IDs | boxes | dominant | other IDs | unmatched | on overflow ID | ID of other class")
    for k, v in ct.items():
        print(f"   {k:9s} {v['gt_ids']:6d} {v['pred_ids']:8d} {v['boxes']:7d} {v['dominant'] * 100:8.1f}% {v['other'] * 100:8.1f}% "
              f"{v['unmatched'] * 100:8.1f}% {v['on_overflow'] * 100:12.1f}% {v['other_class'] * 100:12.1f}%")
    out = paths.ANALYSIS / a.out; out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(config=a.config, name=name, split=a.split, class_table=ct, reentry=reentry, continuity=float(np.mean(cont)), failures=failures,
                   mass=mass), open(out / f"errors_{a.config}.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
