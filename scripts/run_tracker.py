"""Run the OFFICIAL ByteTrack / BoT-SORT tracker code on cached 25 fps test detections.

Reference code is used unmodified from ref/ByteTrack (ifzhang, d1bf019) and ref/BoT-SORT (NirAharon, 2519854).
Runtime shims only, no edits to their files:
  - numpy 2 removed np.float/np.int/np.bool, which their matching code uses -> aliased back to builtins;
  - BoT-SORT imports fast_reid at module level even with ReID off -> stubbed (ReID is off by default);
  - BoT-SORT's GMC.apply is replaced by a lookup into gmc/<VID>.npy, the precomputed warps from the official
    GMC class (scripts/cache_gmc.py). This is the same idea as the repo's own 'file' CMC mode.

Hyperparameters = the official evaluation scripts' defaults (ByteTrack tools/track.py; BoT-SORT
tools/track_yolov7.py, except cmc sparseOptFlow because 'file' warps exist only for MOT17/20).
The pedestrian output filter (drop boxes with w/h > 1.6) is NOT applied: 53% of CholecTrack20 test GT boxes are
wider than that, and the leaderboard baselines' DetA (~70.7) shows the paper did not apply it either.
min_box_area = 10 is kept.

The tracker sees every frame (25 fps). Output is written only for annotated frames, renumbered through each
sequence's frame_map.txt, into trackers/CholecTrack20-<p>-test/<name>/data/<VID>.txt for all 3 perspectives
(the tracker output is perspective-agnostic; only the GT ids differ).
"""
import argparse
import sys
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from dets import load_dets  # noqa: E402

VIDS = ["VID01", "VID06", "VID07", "VID111", "VID12", "VID25", "VID39", "VID92"]
PERSPECTIVES = ["intraoperative", "intracorporeal", "visibility"]
W, H = 854, 480

PRESETS = {
    # ByteTrack tools/track.py defaults (MOT17 evaluation)
    "bytetrack": dict(track_thresh=0.6, track_buffer=30, match_thresh=0.9, mot20=False),
    # BoT-SORT tools/track_yolov7.py defaults (MOT17 evaluation), ReID off as by default
    "botsort": dict(track_high_thresh=0.5, track_low_thresh=0.1, new_track_thresh=0.6, track_buffer=30,
                    match_thresh=0.8, mot20=False, cmc_method="sparseOptFlow", with_reid=False,
                    proximity_thresh=0.5, appearance_thresh=0.25, name="CTK20", ablation=False),
}


def _shims():
    for k, v in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, k):
            setattr(np, k, v)
    if "fast_reid.fast_reid_interfece" not in sys.modules:
        pkg = types.ModuleType("fast_reid")
        mod = types.ModuleType("fast_reid.fast_reid_interfece")
        mod.FastReIDInterface = None
        sys.modules["fast_reid"], sys.modules["fast_reid.fast_reid_interfece"] = pkg, mod


def make_tracker(kind, args, frame_rate):
    _shims()
    if kind == "bytetrack":
        # import only yolox.tracker: yolox/__init__.py pulls in training utilities (loguru etc.) the tracker never uses
        if "yolox" not in sys.modules:
            pkg = types.ModuleType("yolox")
            pkg.__path__ = [str(paths.BYTETRACK / "yolox")]
            sys.modules["yolox"] = pkg
        from yolox.tracker.byte_tracker import BYTETracker
        from yolox.tracker.basetrack import BaseTrack
        BaseTrack._count = 0  # ByteTrack never resets its global id counter between sequences
        return BYTETracker(args, frame_rate=frame_rate)
    sys.path.insert(0, str(paths.BOTSORT))
    from tracker.bot_sort import BoTSORT
    return BoTSORT(args, frame_rate=frame_rate)


def frame_map(vid):
    m = {}
    for ln in open(paths.GT_MOT / "CholecTrack20-intraoperative-test" / vid / "frame_map.txt"):
        idx, orig = ln.strip().split(",")
        m[int(orig)] = int(idx)
    return m


def run_video(job):
    kind, vid, det_run, drop_oob, frame_rate, overrides = job
    args = types.SimpleNamespace(**{**PRESETS[kind], **overrides})
    tracker = make_tracker(kind, args, frame_rate)
    d = load_dets(det_run, vid, drop_oob=drop_oob)
    order = np.argsort(d["frame"], kind="stable")
    fr = d["frame"][order]
    arr = np.concatenate([d["xyxy"][order], d["conf"][order, None]], axis=1).astype(np.float64)
    starts = np.searchsorted(fr, np.arange(d["n_frames"] + 1))
    if kind == "botsort":
        warps = np.load(paths.GMC / f"{vid}.npy").astype(np.float64)
        assert len(warps) == d["n_frames"], (vid, len(warps), d["n_frames"])
        cur = {"f": 0}
        tracker.gmc.apply = lambda img, dets=None: warps[cur["f"]]
    fmap = frame_map(vid)
    rows, ids = [], set()
    for f in range(d["n_frames"]):
        dets = arr[starts[f]:starts[f + 1]]
        if kind == "bytetrack":
            online = tracker.update(dets, (H, W), (H, W))
        else:
            cur["f"] = f
            online = tracker.update(dets, None)
        if f in fmap:
            for t in online:
                x, y, w, h = t.tlwh
                if w * h > 10:  # official min_box_area; no aspect-ratio filter (see module docstring)
                    rows.append(f"{fmap[f]},{t.track_id},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{t.score:.3f},-1,-1,-1\n")
                    ids.add(t.track_id)
    return vid, rows, len(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tracker", choices=list(PRESETS))
    ap.add_argument("--name", default=None, help="output tracker name (default: ByteTrack / BoT-SORT)")
    ap.add_argument("--dets", default=paths.CACHE_TEST_DETS.name, help="detection cache under experiments/cache/")
    ap.add_argument("--exp", required=True, help="tracking experiment folder under experiments/track/, e.g. TRK03_bytetrack")
    ap.add_argument("--keep-oob", action="store_true", help="do NOT drop detections on Out-of-Body frames")
    ap.add_argument("--frame-rate", type=float, default=30.0,
                    help="value passed to the tracker; official eval scripts use the default 30 (buffer = 30 frames)")
    ap.add_argument("--set", nargs="*", default=[], help="override hyperparameters, e.g. track_buffer=60")
    a = ap.parse_args()
    name = a.name or {"bytetrack": "ByteTrack", "botsort": "BoT-SORT"}[a.tracker]
    over = {}
    for kv in a.set:
        k, v = kv.split("=")
        over[k] = type(PRESETS[a.tracker][k])(v) if not isinstance(PRESETS[a.tracker][k], bool) else v == "True"
    jobs = [(a.tracker, v, a.dets, not a.keep_oob, a.frame_rate, over) for v in VIDS]
    total_rows, total_ids = 0, 0
    with ProcessPoolExecutor(8) as ex:
        for vid, rows, nid in ex.map(run_video, jobs):
            for p in PERSPECTIVES:
                dst = paths.track_exp(a.exp) / f"CholecTrack20-{p}-test" / name / "data"
                dst.mkdir(parents=True, exist_ok=True)
                (dst / f"{vid}.txt").write_text("".join(rows))
            total_rows += len(rows); total_ids += nid
            print(f"{name} {vid}: {len(rows)} boxes on annotated frames, {nid} ids", flush=True)
    print(f"{name} TOTAL: {total_rows} boxes (#Dets), {total_ids} ids (#IDs)  [settings {PRESETS[a.tracker] | over}]")


if __name__ == "__main__":
    main()
