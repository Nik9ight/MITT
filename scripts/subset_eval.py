"""Per-challenge subset evaluation ("subset-approx", EXPERIMENT_PLAN v2 §4; RESEARCH_LOG step 27).

CholecTrack20 carries visual-challenge flags per GT box (crowded, occluded, bleeding, smoke, blurred, undercoverage = trocar
view, reflection, stainedlens = fouled lens). A sequence frame belongs to a challenge subset when any GT box in it carries the
flag. Subset metrics = TrackEval (HOTA / CLEAR / Identity, class-agnostic as run_eval.py) on a copy of the GT and tracker files
that keeps only the rows on the subset's frames; every other frame becomes an empty timestep for both sides.

Validation (P0.6): the "all" subset must reproduce the full-set numbers exactly (`python subset_eval.py --check`).
Labels come from labels.py (VID30 frames <-> VID31.json). Val only by default: never run subsets on test during development
(no test breakdowns, RESEARCH_LOG §2.10).

Usage:
  python subset_eval.py --counts                          # subset sizes on val (frames, GT boxes)
  python subset_eval.py --check --exp TRK22_lost-sec_valsel --tracker <name>
"""
import argparse, shutil, sys, tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
import labels  # noqa: E402

FLAGS = ["crowded", "occluded", "bleeding", "smoke", "blurred", "undercoverage", "reflection", "stainedlens"]
NAMES = {"occluded": "occlusion", "blurred": "blur", "undercoverage": "trocar_view", "stainedlens": "fouled_lens"}
VISUAL = {"smoke", "blurred", "reflection", "stainedlens", "undercoverage"}  # image degradations (aHOTA, plan v2 §4)
# pooled target subsets used by the plan's experiments (§9-§12)
POOLED = {
    "smoke_refl_blur": {"smoke", "reflection", "blurred"},
    "crowded_occl": {"crowded", "occluded"},
    "smoke_occl": {"smoke", "occluded"},
    "blur_refl": {"blurred", "reflection"},
}
PERSP = ["intraoperative", "intracorporeal", "visibility"]
SPLIT_DIR = {"val": "Validation", "train": "Training"}
MIN_FRAMES = 100  # plan v2 §4: a subset with fewer val frames cannot be a decision target


def subset_names():
    return ["all", "clean", "any_adverse", "visual"] + [NAMES.get(f, f) for f in FLAGS] + list(POOLED)


@lru_cache(maxsize=None)
def frame_flags(split="val"):
    """{vid: {sequence frame (1-based, as in gt.txt): frozenset of flags}} over every frame of the GT sequence."""
    assert split in SPLIT_DIR, "subset evaluation is val/train only during development (no test breakdowns)"
    out = {}
    seqs = [l.strip() for l in open(paths.GT_MOT / "seqmaps" / f"CholecTrack20-intraoperative-{split}.txt")][1:]
    for vid in seqs:
        ann = labels.load_labels(labels.DATA_ROOT / SPLIT_DIR[split] / vid)["annotations"]
        fm = {}
        for ln in open(paths.GT_MOT / f"CholecTrack20-intraoperative-{split}" / vid / "frame_map.txt"):
            i, orig = ln.strip().split(","); fm[int(i)] = orig
        out[vid] = {i: frozenset(f for o in ann.get(orig, []) for f in FLAGS if o.get(f, 0)) for i, orig in fm.items()}
    return out


def subset_frames(name, split="val"):
    """{vid: set of sequence frames} for a subset name from subset_names()."""
    inv = {v: k for k, v in NAMES.items()}
    res = {}
    for vid, ff in frame_flags(split).items():
        if name == "all":
            keep = set(ff)
        elif name == "clean":
            keep = {i for i, f in ff.items() if not f}
        elif name == "any_adverse":
            keep = {i for i, f in ff.items() if f}
        elif name == "visual":
            keep = {i for i, f in ff.items() if f & VISUAL}
        elif name in POOLED:
            keep = {i for i, f in ff.items() if f & POOLED[name]}
        else:
            flag = inv.get(name, name)
            assert flag in FLAGS, name
            keep = {i for i, f in ff.items() if flag in f}
        res[vid] = keep
    return res


def _filter(src, dst, keep):
    rows = [ln for ln in open(src) if ln.strip() and int(ln.split(",", 1)[0]) in keep]
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("".join(rows))
    return len(rows)


def evaluate(root, tracker, subsets, split="val", persp=PERSP):
    """Subset metrics for one tracker of a TRK experiment folder. Returns {subset: {n_frames, n_gt, <persp>: metrics}}."""
    from run_eval import run as _unused  # noqa: F401  (puts TrackEval on sys.path)
    import trackeval
    root = Path(root)
    out = {}
    with tempfile.TemporaryDirectory(dir=root, prefix="_subset_") as tmp:
        tmp = Path(tmp)
        for name in subsets:
            fr = subset_frames(name, split)
            res = {"n_frames": int(sum(len(v) for v in fr.values()))}
            for p in persp:
                bench = f"CholecTrack20-{p}"
                gsrc = paths.GT_MOT / f"{bench}-{split}"
                gdst = tmp / name / "gt" / f"{bench}-{split}"
                tdst = tmp / name / "trk" / f"{bench}-{split}"
                n_gt = 0
                for vid, keep in fr.items():
                    (gdst / vid).mkdir(parents=True, exist_ok=True)
                    shutil.copy(gsrc / vid / "seqinfo.ini", gdst / vid / "seqinfo.ini")
                    n_gt += _filter(gsrc / vid / "gt" / "gt.txt", gdst / vid / "gt" / "gt.txt", keep)
                    _filter(root / f"{bench}-{split}" / tracker / "data" / f"{vid}.txt",
                            tdst / tracker / "data" / f"{vid}.txt", keep)
                res["n_gt"] = n_gt
                d_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
                d_cfg.update({"GT_FOLDER": str(gdst), "TRACKERS_FOLDER": str(tdst), "BENCHMARK": bench, "SPLIT_TO_EVAL": split,
                              "SEQMAP_FILE": str(paths.GT_MOT / "seqmaps" / f"{bench}-{split}.txt"),
                              "GT_LOC_FORMAT": "{gt_folder}/{seq}/gt/gt.txt", "DO_PREPROC": False,
                              "TRACKER_SUB_FOLDER": "data", "SKIP_SPLIT_FOL": True, "CLASSES_TO_EVAL": ["pedestrian"],
                              "TRACKERS_TO_EVAL": [tracker], "PRINT_CONFIG": False})
                e_cfg = trackeval.Evaluator.get_default_eval_config()
                e_cfg.update({"USE_PARALLEL": False, "PRINT_RESULTS": False, "PRINT_CONFIG": False, "TIME_PROGRESS": False,
                              "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False,
                              "DISPLAY_LESS_PROGRESS": True})
                mets = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
                r, _ = trackeval.Evaluator(e_cfg).evaluate([trackeval.datasets.MotChallenge2DBox(d_cfg)], mets)
                c = r["MotChallenge2DBox"][tracker]["COMBINED_SEQ"]["pedestrian"]
                res[p] = {k: float(np.mean(c["HOTA"][k])) * 100 for k in ("HOTA", "DetA", "AssA", "LocA", "DetPr", "DetRe")}
                res[p].update(MOTA=float(c["CLEAR"]["MOTA"]) * 100, IDF1=float(c["Identity"]["IDF1"]) * 100,
                              IDSW=int(c["CLEAR"]["IDSW"]), Frag=int(c["CLEAR"]["Frag"]))
            res["mHOTA"] = float(np.mean([res[p]["HOTA"] for p in persp]))
            out[name] = res
    return out


def counts(split="val"):
    gt_boxes = {}
    for vid in frame_flags(split):
        n = {}
        for ln in open(paths.GT_MOT / f"CholecTrack20-intraoperative-{split}" / vid / "gt" / "gt.txt"):
            t = int(ln.split(",", 1)[0]); n[t] = n.get(t, 0) + 1
        gt_boxes[vid] = n
    rows = []
    for name in subset_names():
        fr = subset_frames(name, split)
        nf = sum(len(v) for v in fr.values())
        nb = sum(gt_boxes[v].get(i, 0) for v, s in fr.items() for i in s)
        per = " ".join(f"{v}:{len(s)}" for v, s in fr.items())
        rows.append((name, nf, nb, per))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", action="store_true")
    ap.add_argument("--check", action="store_true", help="all-frames filter must reproduce the full-set metrics exactly")
    ap.add_argument("--exp"); ap.add_argument("--tracker")
    ap.add_argument("--subsets", nargs="*", default=None)
    a = ap.parse_args()
    if a.counts:
        for name, nf, nb, per in counts():
            flag = "" if nf >= MIN_FRAMES else "  < 100 frames: not a decision target"
            print(f"{name:16s} frames {nf:5d}  GT boxes {nb:5d}   ({per}){flag}")
    if a.check:
        import json
        root = paths.track_exp(a.exp)
        full = json.load(open(root / "results" / "val" / f"{a.tracker}.json"))
        sub = evaluate(root, a.tracker, ["all"])["all"]
        ok = True
        for p in PERSP:
            for k in ("HOTA", "DetA", "AssA", "LocA", "MOTA", "IDF1", "IDSW", "Frag"):
                same = full[p][k] == sub[p][k]
                ok &= same
                if not same:
                    print("MISMATCH", p, k, full[p][k], sub[p][k])
        print("SUBSET CHECK", "PASS (all-frames filter == full set, exactly)" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    if a.subsets is not None and a.exp:
        import json
        print(json.dumps(evaluate(paths.track_exp(a.exp), a.tracker, a.subsets or subset_names()), indent=1))


if __name__ == "__main__":
    main()
