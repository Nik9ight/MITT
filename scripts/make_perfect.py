"""Emit a 'perfect tracker' whose predictions are the ground truth.

Harness sanity check: TrackEval must score this 100 on HOTA/MOTA/IDF1.
"""
import sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import paths  # noqa: E402
import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default=str(paths.GT_MOT))
    ap.add_argument("--out", default=str(paths.track_exp("TRK01_gt-perfect")))
    ap.add_argument("--split", default="test")
    ap.add_argument("--name", default="Perfect")
    a = ap.parse_args()

    for pname in ["intraoperative", "intracorporeal", "visibility"]:
        bench = f"CholecTrack20-{pname}-{a.split}"
        src = Path(a.gt) / bench
        dst = Path(a.out) / bench / a.name / "data"
        dst.mkdir(parents=True, exist_ok=True)
        n = 0
        for seq in sorted(p for p in src.iterdir() if p.is_dir()):
            lines = []
            for ln in open(seq / "gt" / "gt.txt"):
                fr, tid, x, y, w, h, _c, _cls, _v = ln.strip().split(",")
                lines.append(f"{fr},{tid},{x},{y},{w},{h},1,-1,-1,-1\n")
            (dst / f"{seq.name}.txt").write_text("".join(lines))
            n += len(lines)
        print(f"{pname:15s} -> {dst}  ({n} boxes)")


if __name__ == "__main__":
    main()
