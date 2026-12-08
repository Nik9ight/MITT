"""Build a YOLO-format dataset from CholecTrack20 train/val frames.

Images are symlinked (dataset stays read-only, no 20GB copy); labels are written
fresh under data_prep/yolo_datasets/. tool_bbox is normalized tlwh -> YOLO normalized cxcywh.
"""
import json, os, glob
from pathlib import Path

from labels import load_labels, videos

import paths  # noqa: E402
ROOT = paths.DATA
OUT = paths.YOLO_DS / "YD2_remap"  # YD1_misfiled-labels = pre-remap data used by DET01-03
TOOLS = ["grasper", "bipolar", "hook", "scissors", "clipper", "irrigator", "specimen-bag"]
SPLITS = {"train": "Training", "val": "Validation"}


def build(split, srcdir, negatives=False):
    img_d, lbl_d = OUT / "images" / split, OUT / "labels" / split
    img_d.mkdir(parents=True, exist_ok=True)
    lbl_d.mkdir(parents=True, exist_ok=True)
    n_img = n_box = n_miss = n_clip = n_bad = n_neg = 0

    for vdir in videos(ROOT / srcdir):
        name = vdir.name
        d = load_labels(vdir)
        anns = d["annotations"]
        # map int(frame number) -> actual file, so padding differences don't matter
        frames = {int(p.stem): p for p in (vdir / "Frames").glob("*.png")}

        for k, objs in anns.items():
            fi = int(k)
            src = frames.get(fi)
            if src is None:
                n_miss += 1
                continue
            stem = f"{name}_{fi:06d}"
            link = img_d / f"{stem}.png"
            if not link.exists():
                link.symlink_to(src)

            lines = []
            for o in objs:
                x, y, w, h = o["tool_bbox"]
                if w <= 0 or h <= 0:   # [-1,-1,-1,-1] = tracked but unlocalized
                    n_bad += 1
                    continue
                cx, cy = x + w / 2, y + h / 2
                if not (0 <= cx <= 1 and 0 <= cy <= 1):
                    n_clip += 1
                cx, cy = min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0)
                w, h = min(w, 1.0), min(h, 1.0)
                lines.append(f"{o['instrument']} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                n_box += 1
            (lbl_d / f"{stem}.txt").write_text("\n".join(lines) + "\n")
            n_img += 1

        if negatives:
            for fi, src in sorted(frames.items()):
                if str(fi) in anns:
                    continue
                stem = f"{name}_{fi:06d}"
                link = img_d / f"{stem}.png"
                if not link.exists():
                    link.symlink_to(src)
                (lbl_d / f"{stem}.txt").write_text("")
                n_neg += 1

    print(f"{split:5s} images={n_img:6d} boxes={n_box:6d} missing_frames={n_miss} centers_clipped={n_clip} degenerate_skipped={n_bad} negatives={n_neg}")
    return n_img, n_box


def main():
    global OUT
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--negatives", action="store_true", help="include tool-free frames as negatives")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    OUT = Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    for s, sd in SPLITS.items():
        build(s, sd, negatives=a.negatives and s == "train")  # val must stay comparable across runs
    yaml = OUT / "cholectrack20.yaml"
    yaml.write_text(
        f"path: {OUT}\ntrain: images/train\nval: images/val\n\nnames:\n"
        + "".join(f"  {i}: {t}\n" for i, t in enumerate(TOOLS))
    )
    print("wrote", yaml)


if __name__ == "__main__":
    main()
