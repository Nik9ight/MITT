"""Run TrackEval (HOTA / CLEAR / Identity) on CholecTrack20 perspectives."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
sys.path.insert(0, str(paths.TRACKEVAL))

import trackeval  # noqa: E402

PERSPECTIVES = ["intraoperative", "intracorporeal", "visibility"]
REPORT = ["HOTA", "DetA", "AssA", "LocA", "MOTA", "MOTP", "IDF1", "IDSW", "MT", "PT", "ML", "Frag"]


def run(pname, split, trackers, tracker_list):
    bench = f"CholecTrack20-{pname}"
    d_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    d_cfg.update({
        "GT_FOLDER": str(paths.GT_MOT / f"{bench}-{split}"),
        "TRACKERS_FOLDER": str(Path(trackers) / f"{bench}-{split}"),
        "BENCHMARK": bench,
        "SPLIT_TO_EVAL": split,
        "SEQMAP_FILE": str(paths.GT_MOT / "seqmaps" / f"{bench}-{split}.txt"),
        "GT_LOC_FORMAT": "{gt_folder}/{seq}/gt/gt.txt",
        "DO_PREPROC": False,          # not MOT17 pedestrians; no distractor removal
        "TRACKER_SUB_FOLDER": "data",
        "SKIP_SPLIT_FOL": True,
        "CLASSES_TO_EVAL": ["pedestrian"],
        "TRACKERS_TO_EVAL": tracker_list,
        "PRINT_CONFIG": False,
    })
    e_cfg = trackeval.Evaluator.get_default_eval_config()
    e_cfg.update({"USE_PARALLEL": False, "PRINT_RESULTS": False, "PRINT_CONFIG": False,
                  "TIME_PROGRESS": False, "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False,
                  "PLOT_CURVES": False, "DISPLAY_LESS_PROGRESS": True})
    ev = trackeval.Evaluator(e_cfg)
    mets = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    res, _ = ev.evaluate([trackeval.datasets.MotChallenge2DBox(d_cfg)], mets)
    return res["MotChallenge2DBox"]


def flatten(seq_res):
    import numpy as np
    out = {}
    for group in seq_res.values():
        for k, v in group.items():
            out[k] = float(np.mean(v)) if hasattr(v, "__len__") else float(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trackers", required=True, help="tracking experiment: folder name under experiments/track/ or a path")
    ap.add_argument("--split", default="test")
    ap.add_argument("--tracker", nargs="+", default=["Perfect"])
    a = ap.parse_args()
    a.trackers = str(a.trackers if "/" in a.trackers else paths.track_exp(a.trackers))

    for tname in a.tracker:
        print(f"\n=== {tname} [{a.split}] ===")
        print(f"{'perspective':16s}" + "".join(f"{m:>8s}" for m in REPORT))
        for p in PERSPECTIVES:
            r = run(p, a.split, a.trackers, [tname])
            comb = r[tname]["COMBINED_SEQ"]["pedestrian"]
            f = flatten(comb)
            row = ""
            for m in REPORT:
                v = f.get(m, float("nan"))
                row += f"{v * 100:8.1f}" if m in ("HOTA", "DetA", "AssA", "LocA", "MOTA", "MOTP", "IDF1") else f"{v:8.0f}"
            print(f"{p:16s}{row}")


if __name__ == "__main__":
    main()
