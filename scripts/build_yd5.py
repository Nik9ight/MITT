"""YD5: YD2 train with challenge-balanced oversampling (EXPERIMENT_PLAN v2 B1e, RESEARCH_LOG step 30).

A train frame is repeated by the largest factor among its GT boxes' flags: reflection or blurred -> x3; smoke or stainedlens
(fouled lens) -> x2; otherwise x1 (frame-level flags, as in subset_eval.py). Images are symlinks to the read-only dataset (the
same targets as YD2's), repeats are named <stem>_bal<k>.png; labels are copied from YD2. val = YD2 val (symlinked folder).
Usage: python build_yd5.py   (refuses to overwrite an existing YD5)
"""
import json, os, shutil, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from labels import DATA_ROOT, load_labels, videos  # noqa: E402

SRC = paths.YOLO_DS / "YD2_remap"
OUT = paths.YOLO_DS / "YD5_remap-challenge-bal"
FACTOR = [({"reflection", "blurred"}, 3), ({"smoke", "stainedlens"}, 2)]


def main():
    assert not OUT.exists(), f"{OUT} exists; YD5 is built once"
    (OUT / "images" / "train").mkdir(parents=True); (OUT / "labels" / "train").mkdir(parents=True)
    (OUT / "images" / "val").symlink_to(SRC / "images" / "val"); (OUT / "labels" / "val").symlink_to(SRC / "labels" / "val")
    flags = {}
    for vd in videos(DATA_ROOT / "Training"):
        for k, objs in load_labels(vd)["annotations"].items():
            flags[f"{vd.name}_{int(k):06d}"] = {f for o in objs for f in ("reflection", "blurred", "smoke", "stainedlens") if o.get(f, 0)}
    n = {1: 0, 2: 0, 3: 0}; total = 0
    for img in sorted((SRC / "images" / "train").iterdir()):
        stem = img.stem
        fac = next((f for fl, f in FACTOR if flags.get(stem, set()) & fl), 1)
        n[fac] += 1
        target = os.readlink(img)
        lab = SRC / "labels" / "train" / f"{stem}.txt"
        for r in range(fac):
            name = stem if r == 0 else f"{stem}_bal{r}"
            (OUT / "images" / "train" / f"{name}.png").symlink_to(target)
            shutil.copy(lab, OUT / "labels" / "train" / f"{name}.txt")
            total += 1
    (OUT / "cholectrack20.yaml").write_text((SRC / "cholectrack20.yaml").read_text().replace(str(SRC), str(OUT)))
    info = dict(frames_by_factor={str(k): v for k, v in n.items()}, train_images=total, rule=[[sorted(fl), f] for fl, f in FACTOR])
    json.dump(info, open(OUT / "build_info.json", "w"), indent=1)
    (OUT / "README.txt").write_text(f"YD2_remap train with challenge-balanced oversampling (build_yd5.py, step 30): {info}\n")
    print(info)


if __name__ == "__main__":
    main()
