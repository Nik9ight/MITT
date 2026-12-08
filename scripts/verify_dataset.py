"""Read-only verification of the local CholecTrack20 copy against its ground-truth JSONs
and the facts published in the official repo (github.com/CAMMA-public/cholectrack20).

Opens dataset files for reading only; the report is written to work/.
"""
import csv, json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
from PIL import Image

ROOT = "/home/imran/Desktop/Surgi_Track/data >"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402
OUT = str(paths.VERIFICATION / "dataset_verification.json")

# Official split (README: 10 train / 2 val / 8 test; TrackEval VALID_SEQS / SEQ_TO_EVAL)
SPLITS = {
    "Training": ["VID02", "VID04", "VID103", "VID11", "VID13", "VID17", "VID23", "VID31", "VID37", "VID96"],
    "Validation": ["VID110", "VID30"],
    "Testing": ["VID01", "VID06", "VID07", "VID111", "VID12", "VID25", "VID39", "VID92"],
}
# Test counts published in the official README tracking leaderboard
README_TEST = {"dets": 29994, "intraoperative_track": 70, "intracorporeal_track": 247, "visibility_track": 916}
TRACKS = ["intraoperative_track", "intracorporeal_track", "visibility_track"]
# Keys the official TrackEval CTK20 loader pops from every record
TRACKEVAL_KEYS = ["tool_bbox", "score", "instrument"] + TRACKS
BINARY_KEYS = ["crowded", "visible", "occluded", "bleeding", "smoke", "blurred",
               "undercoverage", "reflection", "stainedlens", "iscrowd", "visibility"]
SENTINEL = [-1, -1, -1, -1]

issues = []


def issue(sev, where, msg):
    issues.append({"severity": sev, "where": where, "msg": msg})


def check_png(path):
    try:
        with Image.open(path) as im:
            size = im.size
            im.load()  # full decode catches truncation
        return path, size, None
    except Exception as e:  # noqa: BLE001
        return path, None, repr(e)


def check_manifest():
    """Every file Synapse says was downloaded must exist and be non-empty; nothing extra."""
    listed = set()
    with open(os.path.join(ROOT, "manifest.csv")) as f:
        for row in csv.DictReader(f):
            listed.add(row["path"])
    on_disk = set()
    for dp, _, fns in os.walk(ROOT):
        for fn in fns:
            on_disk.add(os.path.join(dp, fn))
    missing = sorted(p for p in listed if p not in on_disk)
    empty = sorted(p for p in listed & on_disk if os.path.getsize(p) == 0)
    # top-level and per-folder manifest files are written by the downloader itself
    extra = sorted(p for p in on_disk - listed
                   if os.path.basename(p) not in ("manifest.csv", "SYNAPSE_METADATA_MANIFEST.tsv"))
    for p in missing:
        issue("ERROR", "manifest", f"listed but missing: {p}")
    for p in empty:
        issue("ERROR", "manifest", f"zero-byte file: {p}")
    for p in extra:
        issue("WARN", "manifest", f"on disk but not in manifest: {p}")
    return {"listed": len(listed), "on_disk": len(on_disk), "missing": len(missing),
            "empty": len(empty), "extra": len(extra)}


def check_video(split, vid, pool):
    where = f"{split}/{vid}"
    vdir = os.path.join(ROOT, split, vid)
    d = json.load(open(os.path.join(vdir, f"{vid}.json")))
    r = {"split": split}

    for k in ("info", "annotations", "categories", "video"):
        if k not in d:
            issue("ERROR", where, f"missing top-level key {k}")
    meta = d["video"]
    if meta.get("name") != vid:
        issue("ERROR", where, f"video.name={meta.get('name')}")
    if str(meta.get("split", "")).lower() != split.lower():
        issue("ERROR", where, f"video.split={meta.get('split')} but folder is {split}")
    W, H = meta["width"], meta["height"]
    if (W, H) != (854, 480):
        issue("WARN", where, f"declared {W}x{H}, official scale is 854x480")

    anns = d["annotations"]
    frames = sorted(int(k) for k in anns)
    r["annotated_frames"] = len(frames)
    r["declared_num_frames"] = meta.get("num_frames")
    if meta.get("num_frames") != len(frames):
        issue("INFO", where, f"video.num_frames={meta.get('num_frames')} vs {len(frames)} annotated frame keys")
    if len(set(frames)) != len(anns):
        issue("ERROR", where, "duplicate frame keys after int()")

    ids = {t: set() for t in TRACKS}
    cls = Counter()
    n = sentinel = empty_frames = 0
    oob = 0
    dup_ids_in_frame = 0
    id_class = {t: defaultdict(set) for t in TRACKS}
    for k, recs in anns.items():
        if not recs:
            empty_frames += 1
        seen = {t: Counter() for t in TRACKS}
        for i, rec in enumerate(recs):
            n += 1
            miss = [key for key in TRACKEVAL_KEYS if key not in rec]
            if miss:
                issue("ERROR", where, f"frame {k} obj {i} missing keys needed by official TrackEval: {miss}")
                continue
            b = rec["tool_bbox"]
            if len(b) != 4:
                issue("ERROR", where, f"frame {k} bbox len {len(b)}")
                continue
            if b == SENTINEL:
                sentinel += 1
                issue("WARN", where, f"frame {k} unlocalized sentinel box [-1,-1,-1,-1] "
                      f"(instrument {rec['instrument']})")
            elif b[2] <= 0 or b[3] <= 0:
                issue("ERROR", where, f"frame {k} non-positive box size {b}")
            else:
                x, y, w, h = b
                if x < -0.05 or y < -0.05 or x + w > 1.15 or y + h > 1.15:
                    issue("WARN", where, f"frame {k} box far outside frame {b}")
                if x < 0 or y < 0 or x + w > 1 or y + h > 1:
                    oob += 1
            c = rec["instrument"]
            if c not in range(7):
                issue("ERROR", where, f"frame {k} instrument {c} not in 0..6")
            cls[c] += 1
            if rec["score"] != 1:
                issue("WARN", where, f"frame {k} GT score {rec['score']}")
            for t in TRACKS:
                tid = rec[t]
                if not isinstance(tid, int) or tid < 0:
                    issue("ERROR", where, f"frame {k} {t}={tid}")
                ids[t].add(tid)
                seen[t][tid] += 1
                id_class[t][tid].add(c)
            for bk in BINARY_KEYS:
                if bk in rec and rec[bk] not in (0, 1):
                    issue("WARN", where, f"frame {k} {bk}={rec[bk]}")
            if rec.get("operator") not in (0, 1, 2, 3):
                issue("ERROR", where, f"frame {k} operator={rec.get('operator')}")
        for t in TRACKS:
            dups = [tid for tid, m in seen[t].items() if m > 1]
            if dups:
                dup_ids_in_frame += 1
                issue("ERROR", where, f"frame {k}: {t} id(s) {dups} used twice in one frame")
    for t in TRACKS:
        multi = {tid: sorted(cs) for tid, cs in id_class[t].items() if len(cs) > 1}
        if multi:
            issue("WARN", where, f"{t} ids spanning >1 class: {multi}")

    r.update(dets=n, sentinel_boxes=sentinel, boxes_partly_outside_frame=oob, empty_frame_keys=empty_frames,
             classes=dict(sorted(cls.items())), **{f"ids_{t}": len(ids[t]) for t in TRACKS})

    # Frame stride (README: 1 FPS labels from 25 FPS video)
    strides = Counter(b - a for a, b in zip(frames, frames[1:]))
    r["modal_stride"] = strides.most_common(1)[0][0]
    bad = {s: c for s, c in strides.items() if s % 25}
    if bad:
        issue("WARN", where, f"annotation strides not multiple of 25: {bad}")

    if split in ("Training", "Validation"):
        fdir = os.path.join(vdir, "Frames")
        pngs = sorted(f for f in os.listdir(fdir) if f.endswith(".png"))
        others = [f for f in os.listdir(fdir) if not f.endswith(".png")]
        if others:
            issue("WARN", where, f"non-png files in Frames/: {others[:5]}")
        png_idx = {int(f[:-4]) for f in pngs}
        ann_idx = set(frames)
        missing = sorted(ann_idx - png_idx)
        unlabeled = sorted(png_idx - ann_idx)
        r.update(png_frames=len(pngs), annotated_without_png=len(missing), png_without_annotation=len(unlabeled))
        if missing:
            issue("WARN", where, f"{len(missing)} annotated frames have no PNG "
                  f"(e.g. {missing[:5]}); dets on them: {sum(len(anns[str(i)]) for i in missing)}")
        badsize, corrupt = Counter(), []
        for p, size, err in pool.map(check_png, [os.path.join(fdir, f) for f in pngs], chunksize=64):
            if err:
                corrupt.append(os.path.basename(p))
            elif size != (W, H):
                badsize[size] += 1
        r.update(corrupt_png=len(corrupt), png_size_mismatch=dict((f"{a}x{b}", c) for (a, b), c in badsize.items()))
        if corrupt:
            issue("ERROR", where, f"{len(corrupt)} PNGs fail to decode: {corrupt[:5]}")
        if badsize:
            issue("ERROR", where, f"PNG size differs from declared {W}x{H}: {dict(badsize)}")
    else:
        mp4 = os.path.join(vdir, f"{vid}.mp4")
        cap = cv2.VideoCapture(mp4)
        if not cap.isOpened():
            issue("ERROR", where, "mp4 cannot be opened")
        else:
            fps = cap.get(cv2.CAP_PROP_FPS)
            nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            r.update(mp4_fps=round(fps, 3), mp4_frames=nf, mp4_size=f"{vw}x{vh}", max_annotated_frame=frames[-1])
            if abs(fps - 25) > 1e-3:
                issue("ERROR", where, f"mp4 fps {fps}, README says 25")
            if frames[-1] >= nf:
                issue("ERROR", where, f"last annotated frame {frames[-1]} >= mp4 frame count {nf}")
            if (vw, vh) != (W, H):
                issue("WARN", where, f"mp4 is {vw}x{vh} but JSON declares {W}x{H}; "
                      "normalized boxes are fine, but resize frames before inference")
            # decode the first, middle and last annotated frames to prove the stream is intact end-to-end
            ok_reads = 0
            for fi in (frames[0], frames[len(frames) // 2], frames[-1]):
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, _ = cap.read()
                ok_reads += ok
                if not ok:
                    issue("ERROR", where, f"cannot decode mp4 frame {fi}")
            r["mp4_probe_reads_ok"] = f"{ok_reads}/3"
            cap.release()
    return r


def main():
    report = {"manifest": check_manifest(), "videos": {}, "splits": {}}
    for split, vids in SPLITS.items():
        present = sorted(v for v in os.listdir(os.path.join(ROOT, split)) if v.startswith("VID"))
        if present != sorted(vids):
            issue("ERROR", split, f"videos on disk {present} != official {sorted(vids)}")
    with ProcessPoolExecutor(max_workers=24) as pool:
        for split, vids in SPLITS.items():
            for vid in vids:
                print(f"checking {split}/{vid} ...", file=sys.stderr, flush=True)
                report["videos"][vid] = check_video(split, vid, pool)

    for split in SPLITS:
        vs = [v for v in report["videos"].values() if v["split"] == split]
        s = {"videos": len(vs), "dets": sum(v["dets"] for v in vs),
             "annotated_frames": sum(v["annotated_frames"] for v in vs)}
        # TrackEval counts IDs per sequence and sums them (ids restart per video)
        for t in TRACKS:
            s[f"ids_{t}"] = sum(v[f"ids_{t}"] for v in vs)
        report["splits"][split] = s
    tot = {"dets": sum(s["dets"] for s in report["splits"].values()),
           "annotated_frames": sum(s["annotated_frames"] for s in report["splits"].values())}
    report["total"] = tot

    t = report["splits"]["Testing"]
    report["readme_test_check"] = {
        "dets": [t["dets"], README_TEST["dets"], t["dets"] == README_TEST["dets"]],
        **{k: [t[f"ids_{k}"], v, t[f"ids_{k}"] == v] for k, v in README_TEST.items() if k != "dets"},
    }
    for k, (got, want, ok) in report["readme_test_check"].items():
        if not ok:
            issue("ERROR", "Testing", f"{k}: got {got}, README says {want}")
    # README: "35K frames and 65K instance tool labels"
    if not (34000 <= tot["annotated_frames"] < 36000):
        issue("ERROR", "total", f"{tot['annotated_frames']} annotated frames, README says ~35K")
    if not (64500 <= tot["dets"] < 66000):
        issue("ERROR", "total", f"{tot['dets']} instance labels, README says ~65K")

    report["issues"] = issues
    json.dump(report, open(OUT, "w"), indent=1)
    print(json.dumps({k: report[k] for k in ("manifest", "splits", "total", "readme_test_check")}, indent=1))
    print(json.dumps(report["videos"], indent=None))
    sev = Counter(i["severity"] for i in issues)
    print("ISSUES:", dict(sev))
    groups = Counter((i["severity"], i["where"], i["msg"][:70]) for i in issues)
    for (s, w, m), c in sorted(groups.items()):
        print(f"  [{s}] {w}: {m}" + (f"  (x{c})" if c > 1 else ""))


if __name__ == "__main__":
    main()
