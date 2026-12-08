"""Step 31 diagnostic (RESEARCH_LOG step 31, report only): B1a-d detectors at their grid maximum + a lost_sec sweep. VAL ONLY.

Reads TRK28_planB-det-grid_diag/eval/<tag>.json (written by plan_phaseB.py eval --grid), sweeps lost_sec over {5, 6, 7, 8} s at
S0's config and at each detector's grid-max config, and writes summary.json. S0 (DET07, CACHE18) is included as the check.
"""
import json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from run_hbgm import combine, run_config, VAL_VIDS  # noqa: E402

ROOT = Path(os.environ.get("PLANB_ROOT", paths.track_exp("TRK28_planB-det-grid_diag")))
P3 = ["intraoperative", "intracorporeal", "visibility"]
TAGS = {"D10_smoke": "CACHE27_val-dets-dirfeat_DET10-nms03-DIR02", "D11_specular": "CACHE28_val-dets-dirfeat_DET11-nms03-DIR02",
        "D12_blur": "CACHE32_val-dets-dirfeat_DET12-nms03-DIR02", "D13_fouling": "CACHE33_val-dets-dirfeat_DET13-nms03-DIR02"}
S0_CACHE = "CACHE18_val-dets-dirfeat_DET07-nms03-DIR02"
LOST = [5.0, 6.0, 7.0, 8.0]


def run(name, cache, params):
    s, ps = run_config("val", name, params, root=ROOT / "tracks_lost", quiet=True, caches=dict(test_dets=None, test_dirfeat=None, val=cache))
    return dict(mHOTA=s["mean_HOTA"], HOTA=[s[p]["HOTA"] for p in P3], AssA=[s[p]["AssA"] for p in P3], n_ids=s["n_ids"],
                per_video={v: combine(ps, [v])["mean_HOTA"] for v in VAL_VIDS})


def main():
    s0p = json.load(open(ROOT / "decisions" / "stack.json"))["params"]
    out = {"S0_DET07": dict(own_params=s0p, lost_sec={})}
    for L in LOST:
        out["S0_DET07"]["lost_sec"][L] = run(f"S0_lost{L:g}", S0_CACHE, {**s0p, "lost_sec": L})
    for tag, cache in TAGS.items():
        e = json.load(open(ROOT / "eval" / f"{tag}.json"))
        own, gm = e["own"], e["gridmax"]
        gp = gm["params"]
        row = dict(cache=cache, grid_best=e["grid_best"],
                   own=dict(mHOTA=own["mHOTA"], HOTA=[own[p]["HOTA"] for p in P3], per_video=own["per_video_mHOTA"], n_ids=own["n_ids"]),
                   gridmax=dict(mHOTA=gm["mHOTA"], HOTA=[gm[p]["HOTA"] for p in P3], AssA=[gm[p]["AssA"] for p in P3],
                                per_video=gm["per_video_mHOTA"], n_ids=gm["n_ids"], aHOTA=gm["aHOTA"]),
                   lost_sec_own={}, lost_sec_gridmax={})
        for L in LOST:
            row["lost_sec_own"][L] = run(f"{tag}_own_lost{L:g}", cache, {**s0p, "lost_sec": L})
            row["lost_sec_gridmax"][L] = run(f"{tag}_gm_lost{L:g}", cache, {**gp, "lost_sec": L})
        out[tag] = row
    ref = json.load(open(paths.track_exp("TRK27_planB_valsel") / "eval" / "S0.json"))["own"]
    out["S0_ref"] = dict(mHOTA=ref["mHOTA"], HOTA=[ref[p]["HOTA"] for p in P3], AssA=[ref[p]["AssA"] for p in P3], per_video=ref["per_video_mHOTA"])
    json.dump(out, open(ROOT / "summary.json", "w"), indent=1)
    f = lambda xs: "/".join(f"{x:.1f}" for x in xs)
    print(f"S0 (DET07)   gridmax=own mHOTA {ref['mHOTA']:.2f} ({f(out['S0_ref']['HOTA'])})  lost_sec 5/6/7/8 "
          + " ".join(f"{out['S0_DET07']['lost_sec'][L]['mHOTA']:.2f}" for L in LOST))
    for tag in TAGS:
        r = out[tag]
        print(f"{tag:13s} own {r['own']['mHOTA']:.2f} | gridmax {r['gridmax']['mHOTA']:.2f} ({f(r['gridmax']['HOTA'])}) "
              f"VID110/30 {r['gridmax']['per_video']['VID110']:.1f}/{r['gridmax']['per_video']['VID30']:.1f} | lost_sec own "
              + " ".join(f"{r['lost_sec_own'][L]['mHOTA']:.2f}" for L in LOST) + " | lost_sec gridmax "
              + " ".join(f"{r['lost_sec_gridmax'][L]['mHOTA']:.2f}" for L in LOST) + f" | {r['grid_best']}")


if __name__ == "__main__":
    main()
