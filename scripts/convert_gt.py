"""CholecTrack20 annotations -> MOTChallenge layout for TrackEval.

One benchmark per trajectory perspective (intraoperative / intracorporeal / visibility).
Reads the dataset read-only; writes only under --out.
"""
import argparse
import sys
import configparser
import json
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

from labels import load_labels, videos

DATA_ROOT = paths.DATA
PERSPECTIVES = {
    "intraoperative": "intraoperative_track",
    "intracorporeal": "intracorporeal_track",
    "visibility": "visibility_track",
}
SPLIT_DIRS = {"train": "Training", "val": "Validation", "test": "Testing"}
TOOLS = ["grasper", "bipolar", "hook", "scissors", "clipper", "irrigator", "specimen-bag"]


def write_seq(seq_dir: Path, rows, meta, frame_count):
    gt_dir = seq_dir / "gt"
    gt_dir.mkdir(parents=True, exist_ok=True)
    with open(gt_dir / "gt.txt", "w") as f:
        for r in rows:
            f.write("%d,%d,%.3f,%.3f,%.3f,%.3f,%d,%d,%.6f\n" % r)

    cfg = configparser.ConfigParser()
    cfg.optionxform = str
    cfg["Sequence"] = {
        "name": seq_dir.name,
        "imDir": "img1",
        "frameRate": "1",
        "seqLength": str(frame_count),
        "imWidth": str(meta["width"]),
        "imHeight": str(meta["height"]),
        "imExt": ".png",
    }
    with open(seq_dir / "seqinfo.ini", "w") as f:
        cfg.write(f, space_around_delimiters=False)


def convert(out_root: Path, split: str, clip: bool, per_class: bool):
    src = DATA_ROOT / SPLIT_DIRS[split]
    vids = videos(src)
    summary = {}

    for pname, pkey in PERSPECTIVES.items():
        bench = f"CholecTrack20-{pname}"
        bench_root = out_root / f"{bench}-{split}"
        seq_names, tot_boxes, tot_ids = [], 0, 0

        for vid in vids:
            d = load_labels(vid)
            meta, anns = d["video"], d["annotations"]
            W, H = meta["width"], meta["height"]

            # annotation keys are original 25fps frame numbers; remap to contiguous 1..N
            keys = sorted(anns, key=int)
            fmap = {k: i + 1 for i, k in enumerate(keys)}

            rows, ids = [], set()
            for k in keys:
                for o in anns[k]:
                    x, y, w, h = o["tool_bbox"]
                    if w <= 0 or h <= 0:   # [-1,-1,-1,-1] = tracked but unlocalized
                        continue
                    x, y, w, h = x * W, y * H, w * W, h * H
                    if clip:
                        x2, y2 = min(x + w, W), min(y + h, H)
                        x, y = max(x, 0.0), max(y, 0.0)
                        w, h = max(x2 - x, 0.0), max(y2 - y, 0.0)
                    tid = o[pkey]
                    cls = o["instrument"] + 1 if per_class else 1
                    ids.add(tid)
                    rows.append((fmap[k], tid, x, y, w, h, 1, cls, 1.0))

            write_seq(bench_root / vid.name, rows, meta, len(keys))
            # frame map lets predictions be aligned back to original frame numbers
            with open(bench_root / vid.name / "frame_map.txt", "w") as f:
                for k in keys:
                    f.write(f"{fmap[k]},{k}\n")

            seq_names.append(vid.name)
            tot_boxes += len(rows)
            tot_ids += len(ids)

        seqmap_dir = out_root / "seqmaps"
        seqmap_dir.mkdir(parents=True, exist_ok=True)
        with open(seqmap_dir / f"{bench}-{split}.txt", "w") as f:
            f.write("name\n")
            for s in seq_names:
                f.write(s + "\n")

        summary[pname] = (len(seq_names), tot_boxes, tot_ids)

    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(paths.GT_MOT))
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--clip", action="store_true", help="clip boxes to frame bounds")
    ap.add_argument("--per-class", action="store_true", help="use instrument id as MOT class")
    a = ap.parse_args()

    out_root = Path(a.out)
    for split in a.splits:
        s = convert(out_root, split, a.clip, a.per_class)
        for p, (nseq, nbox, nid) in s.items():
            print(f"{split:5s} {p:15s} seqs={nseq:2d} boxes={nbox:6d} ids={nid:4d}")


if __name__ == "__main__":
    main()
