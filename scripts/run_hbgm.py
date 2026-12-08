"""Run the HBGM tracker (scripts/hbgm.py) on test (25 fps cached detections) or val (1 fps), write MOT files for all three
perspectives, and evaluate with TrackEval (class-agnostic, as the paper; §2.2).

Test: detections = dets.load_dets(drop_oob=True), features = dirfeat/<dets>/<est>/; sequence frame = mp4 frame index.
Val:  dets_val/<dets>/<est>/ (1 fps annotated frames; sequence index i <-> gt frame_map row i+1).

Usage:
  python run_hbgm.py --split test --name SurgiTrack-B                 # defaults (protocol B)
  python run_hbgm.py --split val --name x --set w_dir=0.7 rec_thresh=0.4
  python run_hbgm.py --split val --name x --bank --set cls_pen=0.2 st_gap=3     # step 16: class consensus + stitching
Results: <trackers root>/results/<split>/<name>.json (combined metrics) and .pkl (per-sequence HOTA, for fold selection).
"""
import argparse, json, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from hbgm import DEFAULTS, HBGM  # noqa: E402
from stitch import STITCH_DEFAULTS, enabled, stitch  # noqa: E402

PERSP = {"intraoperative": 3, "intracorporeal": 2, "visibility": 1}  # column in HBGM history rows
TEST_VIDS = ["VID01", "VID06", "VID07", "VID111", "VID12", "VID25", "VID39", "VID92"]
VAL_VIDS = ["VID110", "VID30"]


def default_caches():
    """The live pipeline's caches (paths.py). Candidate pipelines pass their own (CLI --test-dets/--test-dirfeat/--val-cache)."""
    return dict(test_dets=paths.CACHE_TEST_DETS.name, test_dirfeat=paths.CACHE_TEST_DIRFEAT.name, val=paths.CACHE_VAL.name)


ANN_RESIDUE = 1  # every annotated test frame is ≡ 1 (mod 25), so strides 1/5/25 keep all of them (checked 2026-11-01)


def load_seq(split, vid, caches=None, stride=1, repeat=1):
    """stride (test only): the tracker sees every stride-th 25 fps frame (1 -> 25 fps, 5 -> 5 fps, 25 -> 1 fps), on the
    grid that contains every annotated frame. Sequence indices are renumbered; fps is set to 25 / stride.
    repeat (val only; step 20 check C2): every val frame (detections + features) is repeated `repeat` times and played at
    `repeat` fps; only the first copy of each frame is scored. Exercises the high-rate code path without motion or flicker."""
    caches = caches or default_caches()
    if split == "test":
        from dets import load_dets
        d = load_dets(paths.CACHE / caches["test_dets"], vid, drop_oob=True)
        f = np.load(paths.CACHE / caches["test_dirfeat"] / f"{vid}.npz")
        assert np.array_equal(f["frame"], d["frame"])
        fmap = {}
        for ln in open(paths.GT_MOT / "CholecTrack20-intraoperative-test" / vid / "frame_map.txt"):
            i, orig = ln.strip().split(","); fmap[int(orig)] = int(i)
        op = f["op_prob"].astype(np.float32)  # operator probabilities (null, MSLH, ASRH, MSRH), for stitch.py st_op
        if stride == 1:
            return dict(n=d["n_frames"], fps=25.0, frame=d["frame"], xyxy=d["xyxy"], conf=d["conf"],
                        cls=d["cls"].astype(int), feat=f["feat"].astype(np.float32), op=op, to_eval=fmap,
                        sec=np.arange(d["n_frames"]) / 25.0)
        off = ANN_RESIDUE % stride
        assert all(k % stride == off for k in fmap), f"{vid}: annotated frames not on the stride-{stride} grid"
        keep = d["frame"] % stride == off
        return dict(n=len(range(off, d["n_frames"], stride)), fps=25.0 / stride, frame=(d["frame"][keep] - off) // stride,
                    xyxy=d["xyxy"][keep], conf=d["conf"][keep], cls=d["cls"][keep].astype(int),
                    feat=f["feat"][keep].astype(np.float32), op=op[keep], to_eval={(k - off) // stride: i for k, i in fmap.items()},
                    sec=(np.arange(len(range(off, d["n_frames"], stride))) * stride + off) / 25.0)
    z = np.load(paths.CACHE / caches["val"] / f"{vid}.npz")
    n = int(z["n_frames"])
    s = dict(n=n, fps=1.0, frame=z["frame"], xyxy=z["xyxy"], conf=z["conf"], cls=z["cls"].astype(int),
             feat=z["feat"].astype(np.float32), op=z["op_prob"].astype(np.float32), to_eval={i: i + 1 for i in range(n)},
             sec=z["orig_frame"].astype(np.float64) / 25.0)  # real time (tool-free frames are skipped in the val sequence)
    if repeat == 1:
        return s
    R = repeat
    rep = {k: np.concatenate([s[k]] * R) for k in ("xyxy", "conf", "cls", "feat", "op")}
    sec = (s["sec"][:, None] + np.arange(R)[None, :] / R).ravel()  # copy c of frame i at orig time + c / R s
    return dict(n=n * R, fps=float(R), frame=np.concatenate([s["frame"] * R + c for c in range(R)]), **rep,
                to_eval={i * R: i + 1 for i in range(n)}, sec=sec)


CMC_VAL = "CACHE22_val-cmc-masked"  # step 27 A1: per-frame camera-motion warps for the val sequences (cache_cmc.py)


def load_cmc(split, vid, variant, n, repeat=1):
    """A1: (n, 2, 3) warps previous frame -> frame t (identity at t = 0, on fallback, and on val x R repeats).
    variant "sparse_t<tau>": sparse LK + RANSAC with identity when the inlier ratio < tau; "ecc": ECC, identity if not converged."""
    assert split == "val", "the 25 fps test CMC cache is built only at the final evaluation (plan v2 §9 A1)"
    z = np.load(paths.CACHE / CMC_VAL / f"{vid}.npz")
    eye = np.tile(np.array([[1.0, 0, 0], [0, 1.0, 0]]), (len(z["sparse"]), 1, 1))
    if variant.startswith("sparse_t"):
        ok = z["sparse_inlier"] >= float(variant[len("sparse_t"):])
        W = np.where(ok[:, None, None], z["sparse"], eye)
    elif variant == "ecc":
        W = np.where(z["ecc_ok"][:, None, None], z["ecc"], eye)
    else:
        raise ValueError(variant)
    if repeat > 1:
        R = np.tile(np.array([[1.0, 0, 0], [0, 1.0, 0]]), (len(W) * repeat, 1, 1))
        R[::repeat] = W
        W = R
    assert len(W) == n, (vid, len(W), n)
    return W


def track(job):
    split, vid, params, caches, stride, repeat = job
    s = load_seq(split, vid, caches, stride, repeat)
    s["feat"] /= np.maximum(np.linalg.norm(s["feat"], axis=1, keepdims=True), 1e-9)
    order = np.argsort(s["frame"], kind="stable")
    st = np.searchsorted(s["frame"][order], np.arange(s["n"] + 1))
    sp = {**STITCH_DEFAULTS, **{k: v for k, v in params.items() if k in STITCH_DEFAULTS}}
    tr = HBGM(s["fps"], **{k: v for k, v in params.items() if k not in STITCH_DEFAULTS})
    W = load_cmc(split, vid, params["cmc"], s["n"], repeat) if params.get("cmc") else None
    for t in range(s["n"]):
        i = order[st[t]:st[t + 1]]
        tr.step(t, s["xyxy"][i].astype(np.float64), s["conf"][i], s["cls"][i], s["feat"][i],
                warp=None if W is None else W[t], ops=s["op"][i])
    h = None
    if enabled(sp):  # offline stitching (step 16) on the matched rows, before interpolation
        h = np.array(tr.history, dtype=np.float64).reshape(-1, 9)
        g = order[st[h[:, 0].astype(int)] + np.array(tr.hist_j, dtype=int)]  # rows -> global detection index
        h = stitch(h, s["cls"][g], s["feat"][g], s["fps"], sp, same_dir=tr.p["same_dir"], cap=tr.p["iop_bank"], op=s["op"][g],
                   sec=s["sec"])
    rows = tr.outputs(s["fps"], h)
    keep = np.array([int(t) in s["to_eval"] for t in rows[:, 0]], bool) if len(rows) else np.zeros(0, bool)
    rows = rows[keep]
    out = {}
    for p, col in PERSP.items():
        lines = [f"{s['to_eval'][int(r[0])]},{int(r[col])},{r[4]:.2f},{r[5]:.2f},{r[6] - r[4]:.2f},{r[7] - r[5]:.2f},"
                 f"{r[8]:.3f},-1,-1,-1\n" for r in rows]
        out[p] = "".join(lines)
    n_ids = {p: len(np.unique(rows[:, c])) if len(rows) else 0 for p, c in PERSP.items()}
    return vid, out, len(rows), n_ids


def evaluate(split, root, name, vids):
    """TrackEval per perspective; returns combined metrics and per-sequence HOTA result dicts."""
    from run_eval import run as te_run  # adds WORK/TrackEval to sys.path
    summary, per_seq = {}, {}
    for p in PERSP:
        res = te_run(p, split, str(root), [name])[name]
        comb = res["COMBINED_SEQ"]["pedestrian"]
        summary[p] = {k: float(np.mean(comb["HOTA"][k])) * 100 for k in ("HOTA", "DetA", "AssA", "LocA")}
        summary[p].update(MOTA=float(comb["CLEAR"]["MOTA"]) * 100, IDF1=float(comb["Identity"]["IDF1"]) * 100,
                          IDSW=int(comb["CLEAR"]["IDSW"]), Frag=int(comb["CLEAR"]["Frag"]))
        per_seq[p] = {v: res[v]["pedestrian"]["HOTA"] for v in vids}
    summary["mean_HOTA"] = float(np.mean([summary[p]["HOTA"] for p in PERSP]))
    return summary, per_seq


def combine(per_seq, vids):
    """HOTA over a subset of sequences, combined exactly as TrackEval does."""
    import run_eval  # noqa: F401  (adds WORK/TrackEval to sys.path)
    import trackeval
    h = trackeval.metrics.HOTA()
    out = {p: float(np.mean(h.combine_sequences({v: per_seq[p][v] for v in vids})["HOTA"])) * 100 for p in PERSP}
    out["mean_HOTA"] = float(np.mean(list(out.values())))
    return out


def run_config(split, name, params, root, procs=8, quiet=False, caches=None, stride=1, repeat=1):
    vids = TEST_VIDS if split == "test" else VAL_VIDS
    caches = caches or default_caches()
    assert stride == 1 or split == "test", "frame-rate subsampling only applies to the 25 fps test videos"
    assert repeat == 1 or split == "val", "frame repetition is a val-only check (step 20)"
    jobs = [(split, v, params, caches, stride, repeat) for v in vids]
    tot_rows, ids = 0, {p: 0 for p in PERSP}
    with ProcessPoolExecutor(min(procs, len(jobs))) as ex:
        for vid, out, n_rows, n_ids in ex.map(track, jobs):
            for p, text in out.items():
                dst = Path(root) / f"CholecTrack20-{p}-{split}" / name / "data"
                dst.mkdir(parents=True, exist_ok=True)
                (dst / f"{vid}.txt").write_text(text)
            tot_rows += n_rows
            for p in PERSP:
                ids[p] += n_ids[p]
    summary, per_seq = evaluate(split, root, name, vids)
    summary.update(params={**DEFAULTS, **STITCH_DEFAULTS, **params}, n_dets=tot_rows, n_ids=ids, caches=caches, stride=stride,
                   tracker_fps=25.0 / stride if split == "test" else float(repeat))
    if repeat > 1:
        summary["repeat"] = repeat
    rdir = Path(root) / "results" / split
    rdir.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(rdir / f"{name}.json", "w"), indent=1)
    pickle.dump(per_seq, open(rdir / f"{name}.pkl", "wb"))
    if not quiet:
        print(f"=== {name} [{split}]  #Dets {tot_rows}  #IDs {ids}")
        for p in PERSP:
            m = summary[p]
            print(f"{p:15s} HOTA {m['HOTA']:5.1f} DetA {m['DetA']:5.1f} AssA {m['AssA']:5.1f} LocA {m['LocA']:5.1f} "
                  f"MOTA {m['MOTA']:5.1f} IDF1 {m['IDF1']:5.1f} IDSW {m['IDSW']:5d}")
        print(f"mean HOTA {summary['mean_HOTA']:.2f}")
    return summary, per_seq


def add_cache_args(ap):
    d = default_caches()
    ap.add_argument("--test-dets", default=d["test_dets"], help="test detection cache under experiments/cache/")
    ap.add_argument("--test-dirfeat", default=d["test_dirfeat"], help="test direction-feature cache under experiments/cache/")
    ap.add_argument("--val-cache", default=d["val"], help="val detections+features cache under experiments/cache/")


def caches_from(a):
    return dict(test_dets=a.test_dets, test_dirfeat=a.test_dirfeat, val=a.val_cache)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--exp", required=True, help="tracking experiment folder under experiments/track/, e.g. TRK06_hbgm-B-defaults")
    ap.add_argument("--name", required=True, help="tracker name inside the experiment")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--bank", action="store_true", help="intraop identity bank, capacity from training labels (kb.py)")
    add_cache_args(ap)
    ap.add_argument("--stride", type=int, default=1, choices=[1, 5, 25],
                    help="test only: tracker sees every stride-th frame (1 = 25 fps, 5 = 5 fps, 25 = 1 fps)")
    ap.add_argument("--repeat", type=int, default=1, help="val only: repeat every frame R times, played at R fps (step 20 check)")
    a = ap.parse_args()
    params = {}
    if a.bank:
        from kb import intraop_capacity
        params["iop_bank"] = intraop_capacity()
    ALL = {**DEFAULTS, **STITCH_DEFAULTS}
    for kv in a.set:
        k, v = kv.split("=")
        if isinstance(ALL[k], bool):
            params[k] = v == "True"
        elif ALL[k] is None:  # optional: None, a number, or a name (e.g. cmc=sparse_t0.3)
            try:
                params[k] = None if v == "None" else float(v)
            except ValueError:
                params[k] = v
        else:
            params[k] = type(ALL[k])(v)
    run_config(a.split, a.name, params, root=paths.track_exp(a.exp), caches=caches_from(a), stride=a.stride, repeat=a.repeat)


if __name__ == "__main__":
    main()
