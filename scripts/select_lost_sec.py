"""RESEARCH_LOG step 24: choose lost_sec on VAL for the pipeline with the step 21 fixes and NMS 0.3. Never touches test.

Fixed: current hbgm.py (fixes A+B+C, step 23 switches off), TRK16 config + step 20 RI, val cache = paths.CACHE_VAL (CACHE18).
Grid lost_sec in GRID. Rule: max val mean HOTA; exact ties -> closest to the paper's 5 s, then smaller.
Gate: lost_sec 5 reproduces TRK21 NEW__nms0.3 exactly. Check: the winner on val x25 within 0.5 of 1 fps.
  python select_lost_sec.py --exp TRK22_lost-sec_valsel        -> <exp>/selection.json (val selection only)
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from grid_stitch import base  # noqa: E402
from run_hbgm import PERSP, default_caches, run_config  # noqa: E402
from verify_fixes import RI  # noqa: E402

GRID = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 20.0]
PAPER = 5.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True)
    a = ap.parse_args()
    root = paths.track_exp(a.exp)
    bp, _, _ = base("step17")
    sel16 = json.load(open(paths.track_exp("TRK16_stitch-operator-grasper") / "selection.json"))
    params = {**bp, **sel16["winner_params"], **RI}
    caches = default_caches()
    trk21 = json.load(open(paths.track_exp("TRK21_paper-findings_valcheck") / "summary.json"))["runs"]["NEW__nms0.3"]
    assert caches["val"] == paths.CACHE_VAL.name == trk21["caches"]["val"], "live val cache is not the TRK21 NMS 0.3 cache"

    res = {}
    for L in GRID:
        name = f"lost{L:g}"
        s, _ = run_config("val", name, {**params, "lost_sec": L}, root=root, quiet=True, caches=caches)
        res[L] = s
        print(f"lost_sec {L:4g}  val mean {s['mean_HOTA']:.4f} (" + "/".join(f"{s[q]['HOTA']:.2f}" for q in PERSP) + ")  AssA " +
              "/".join(f"{s[q]['AssA']:.1f}" for q in PERSP) + "  #IDs " + "/".join(str(s['n_ids'][q]) for q in PERSP), flush=True)
    gate = abs(res[PAPER]["mean_HOTA"] - trk21["mean_HOTA"]) < 1e-9
    assert gate, f"gate failed: lost_sec 5 gives {res[PAPER]['mean_HOTA']} vs TRK21 {trk21['mean_HOTA']}"
    win = max(GRID, key=lambda L: (res[L]["mean_HOTA"], -abs(L - PAPER), -L))
    s25, _ = run_config("val", f"lost{win:g}_x25", {**params, "lost_sec": win}, root=root, quiet=True, caches=caches, repeat=25)
    c2 = s25["mean_HOTA"] - res[win]["mean_HOTA"]
    out = dict(rule="RESEARCH_LOG step 24: max val mean HOTA over lost_sec; exact ties -> closest to 5 s, then smaller; val only",
               grid=GRID, gate=dict(lost5=res[PAPER]["mean_HOTA"], trk21_nms03=trk21["mean_HOTA"], ok=gate),
               curve={f"{L:g}": dict(mean_HOTA=res[L]["mean_HOTA"], n_ids=res[L]["n_ids"],
                                     **{q: {k: res[L][q][k] for k in ("HOTA", "DetA", "AssA", "IDF1")} for q in PERSP}) for L in GRID},
               winner_lost_sec=win, winner_val=res[win]["mean_HOTA"], paper_value_val=res[PAPER]["mean_HOTA"],
               winner_x25=dict(val_x25=s25["mean_HOTA"], diff=c2, ok=abs(c2) <= 0.5),
               pipeline_params={**params, "lost_sec": win}, det_nms_iou=paths.DET_NMS_IOU,
               caches=dict(val=caches["val"], test_dets=caches["test_dets"], test_dirfeat=caches["test_dirfeat"],
                           note="test caches at NMS 0.3 are reserved and built only for the user-requested final evaluation"),
               test="not run (val selection only; test once, only when the user asks for the final evaluation)")
    json.dump(out, open(root / "selection.json", "w"), indent=1)
    print(f"gate PASS (lost_sec 5 = TRK21 NEW__nms0.3 {trk21['mean_HOTA']:.4f}); winner lost_sec {win:g} val {res[win]['mean_HOTA']:.4f} "
          f"(paper 5 s: {res[PAPER]['mean_HOTA']:.4f}); x25 diff {c2:+.4f}")


if __name__ == "__main__":
    main()
