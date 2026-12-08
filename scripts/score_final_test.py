"""RESEARCH_LOG step 26: score the val-selected pipeline (paths.PIPELINE) ONCE on test - only on the user's request for the final
evaluation (§2.10). Refuses a second run.

1. Checks: the pipeline record matches paths (NMS, val cache); the NMS 0.3 test caches exist for all 8 videos and were built from
   the right inputs (CACHE19: DET07 best.pt at iou 0.3; CACHE20: CACHE19 + DIR02).
2. Val gate: pipeline_params on val must reproduce the recorded winner_val exactly (code unchanged since selection).
3. Test once at 25 fps, scored on the annotated frames -> <PIPELINE>/final_test/; the combined result is added to selection.json.
Only combined metrics are printed (no per-video / per-class breakdowns).
  python score_final_test.py
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from run_hbgm import PERSP, TEST_VIDS, default_caches, run_config  # noqa: E402


def main():
    sel_path = paths.PIPELINE / "selection.json"
    sel = json.load(open(sel_path))
    root = paths.PIPELINE / "final_test"
    assert not (root / "results" / "test").exists() and not isinstance(sel.get("test"), dict), \
        "test already scored once for this pipeline; refusing a second run"
    params = sel["pipeline_params"]
    caches = default_caches()
    assert sel["det_nms_iou"] == paths.DET_NMS_IOU and sel["caches"]["val"] == caches["val"]
    assert caches["test_dets"] == sel["caches"]["test_dets"] and caches["test_dirfeat"] == sel["caches"]["test_dirfeat"]
    for v in TEST_VIDS:
        d = json.load(open(paths.CACHE / caches["test_dets"] / f"{v}.json"))
        f = json.load(open(paths.CACHE / caches["test_dirfeat"] / f"{v}.json"))
        assert (paths.CACHE / caches["test_dets"] / f"{v}.npz").exists() and (paths.CACHE / caches["test_dirfeat"] / f"{v}.npz").exists()
        assert d["iou"] == paths.DET_NMS_IOU and d["conf"] == 0.01 and d["imgsz"] == 640 and Path(d["weights"]) == paths.DET_RUN / "weights" / "best.pt", (v, d)
        assert f["det_run"] == caches["test_dets"] and f["est_run"] == paths.DIR_RUN.name and f["drop_oob"], (v, f)
    print("test caches checked:", caches["test_dets"], caches["test_dirfeat"], flush=True)

    v, _ = run_config("val", "final_val_gate", params, root=root, quiet=True, caches=caches)
    assert abs(v["mean_HOTA"] - sel["winner_val"]) < 1e-9, f"val gate failed: {v['mean_HOTA']} vs {sel['winner_val']}"
    print(f"val gate PASS: {v['mean_HOTA']:.4f} = selection {sel['winner_val']:.4f}", flush=True)

    s, _ = run_config("test", "pipeline_TRK22", params, root=root, quiet=True, caches=caches)
    keep = ("HOTA", "DetA", "AssA", "LocA", "IDF1", "IDSW")
    sel["test"] = dict(name="pipeline_TRK22", tracker_fps=s["tracker_fps"], mean_HOTA=s["mean_HOTA"], n_ids=s["n_ids"], n_dets=s["n_dets"],
                       caches=caches, **{q: {k: s[q][k] for k in keep} for q in PERSP},
                       note="scored once (step 26, user-requested final evaluation); headline whatever its score")
    json.dump(sel, open(sel_path, "w"), indent=1)
    print("TEST (once, 25 fps):", "  ".join(f"{q} HOTA {s[q]['HOTA']:.1f} (DetA {s[q]['DetA']:.1f}, AssA {s[q]['AssA']:.1f}, "
                                            f"IDF1 {s[q]['IDF1']:.1f})" for q in PERSP), flush=True)
    print(f"mean {s['mean_HOTA']:.2f}  #IDs {s['n_ids']}  #dets {s['n_dets']}")


if __name__ == "__main__":
    main()
