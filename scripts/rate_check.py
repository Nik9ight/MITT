"""RESEARCH_LOG step 20: frame-rate-invariant HBGM (hbgm.py kf_sec + ema_sec) - pre-registered val checks. Never touches test.

  C1 (gate): RI = TRK16 config + kf_sec 1.0 + ema_sec True reproduces TRK16's val 66.8286 exactly at 1 fps, with MOT files
             byte-identical to the TRK16 tracker's (both are re-run here; the TRK16 grid did not keep its MOT files).
  C2 (gate): on "val x25" (every val frame repeated 25 times, played at 25 fps, first copy scored; run_hbgm --repeat) RI is
             within 0.5 mean HOTA of its 1 fps score.
  Report only (val x25, never used for a choice): the TRK16 tracker, kf_sec alone, ema_sec alone.
Adopted iff C1 and C2 pass. Output: <exp>/summary.json.
  python rate_check.py --exp TRK19_rate-invariant-hbgm_valcheck
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from grid_stitch import base  # noqa: E402
from run_hbgm import PERSP, VAL_VIDS, run_config  # noqa: E402

RI = dict(kf_sec=1.0, ema_sec=True)
C2_TOL = 0.5


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True)
    a = ap.parse_args()
    root = paths.track_exp(a.exp)
    bp, caches, _ = base("step17")
    sel = json.load(open(paths.track_exp("TRK16_stitch-operator-grasper") / "selection.json"))
    assert sel["base_params"] == json.loads(json.dumps(bp)), "TRK16 base differs from grid_stitch.base('step17')"
    trk16 = {**bp, **sel["winner_params"]}
    trk16_val = sel["winner_val"]

    runs = [("trk16_1fps", trk16, 1), ("RI_1fps", {**trk16, **RI}, 1),
            ("RI_x25", {**trk16, **RI}, 25),
            ("trk16_x25", trk16, 25), ("kf_only_x25", {**trk16, "kf_sec": 1.0}, 25), ("ema_only_x25", {**trk16, "ema_sec": True}, 25)]
    res = {}
    for name, p, rep in runs:
        s, _ = run_config("val", name, p, root=root, quiet=True, caches=caches, repeat=rep)
        res[name] = s
        print(f"{name:13s} val mean HOTA {s['mean_HOTA']:.4f} (" + "/".join(f"{s[q]['HOTA']:.1f}" for q in PERSP) +
              f")  DetA {s['intraoperative']['DetA']:.1f}  #IDs " + "/".join(str(s['n_ids'][q]) for q in PERSP), flush=True)

    same_files = all((root / f"CholecTrack20-{q}-val" / "trk16_1fps" / "data" / f"{v}.txt").read_bytes() ==
                     (root / f"CholecTrack20-{q}-val" / "RI_1fps" / "data" / f"{v}.txt").read_bytes()
                     for q in PERSP for v in VAL_VIDS)
    c1 = dict(trk16_val=trk16_val, trk16_1fps=res["trk16_1fps"]["mean_HOTA"], RI_1fps=res["RI_1fps"]["mean_HOTA"],
              mot_files_identical=same_files)
    c1["pass"] = bool(abs(c1["trk16_1fps"] - trk16_val) < 1e-9 and abs(c1["RI_1fps"] - trk16_val) < 1e-9 and same_files)
    c2 = dict(RI_x25=res["RI_x25"]["mean_HOTA"], RI_1fps=res["RI_1fps"]["mean_HOTA"], tol=C2_TOL,
              diff=res["RI_x25"]["mean_HOTA"] - res["RI_1fps"]["mean_HOTA"])
    c2["pass"] = bool(abs(c2["diff"]) <= C2_TOL)
    detail = {n: dict(mean_HOTA=s["mean_HOTA"], tracker_fps=s["tracker_fps"], n_ids=s["n_ids"],
                      **{q: {k: s[q][k] for k in ("HOTA", "DetA", "AssA", "IDF1", "IDSW")} for q in PERSP}) for n, s in res.items()}
    out = dict(rule="RESEARCH_LOG step 20: adopt RI iff C1 and C2 pass; val only", candidate=RI, base_params=trk16, caches=caches,
               C1=c1, C2=c2, adopted=c1["pass"] and c2["pass"], runs=detail,
               report_only=["trk16_x25", "kf_only_x25", "ema_only_x25"],
               test="not run (step 20 is val only; test once, only when the user asks for the final evaluation)")
    json.dump(out, open(root / "summary.json", "w"), indent=1)
    print(f"C1 {'PASS' if c1['pass'] else 'FAIL'}: TRK16 val {trk16_val:.4f}, re-run {c1['trk16_1fps']:.4f}, RI {c1['RI_1fps']:.4f}, "
          f"MOT files identical {same_files}")
    print(f"C2 {'PASS' if c2['pass'] else 'FAIL'}: RI x25 {c2['RI_x25']:.4f} vs 1 fps {c2['RI_1fps']:.4f} (diff {c2['diff']:+.4f}, tol {C2_TOL})")
    print("ADOPTED" if out["adopted"] else "NOT ADOPTED")


if __name__ == "__main__":
    main()
