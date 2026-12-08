"""RESEARCH_LOG step 23: measure the remaining PAPER_VALIDATION.md findings on val (report only). Never touches test.

  finding 1  singular values of the cached DIR02 val direction features (raw, fp16; CACHE09)
  5a         hbgm.py rec_lost  - Lost tracks also enter direction-only recovery (a recovered Lost track keeps all IDs)
  5b         hbgm.py eq11_all  - Eq. 11 over every detection with conf >= new_thresh, matched or not
  NMS        DET07 at the paper's NMS IoU 0.3 (val cache CACHE18, built by cache_val.py --iou 0.3 before this script)
Fixed config = TRK16 + step 20 RI, on two bases: NEW (repo code, step 21 fixes A+B+C) and NEW-B (fix B reverted, verify_fixes.build).
Gates: switches off reproduce TRK20's NEW 64.2970 and NEW_minus_B 66.8443 exactly.
Rule: a variant is recommended if it raises val mean HOTA on both bases; adoption is the user's decision.
  python verify_findings.py --exp TRK21_paper-findings_valcheck --nms-cache CACHE18_val-dets-dirfeat_DET07-nms03-DIR02
"""
import argparse, json, multiprocessing as mp, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hbgm  # noqa: E402
import paths  # noqa: E402
import run_hbgm  # noqa: E402
from grid_stitch import base  # noqa: E402
from run_hbgm import PERSP, VAL_VIDS, run_config  # noqa: E402
from verify_fixes import RI, build  # noqa: E402

VARIANTS = [("off", {}), ("rec_lost", dict(rec_lost=True)), ("eq11_all", dict(eq11_all=True)),
            ("rec_lost+eq11_all", dict(rec_lost=True, eq11_all=True))]


def feature_spectrum(cache):
    F = np.concatenate([np.load(paths.CACHE / cache / f"{v}.npz")["feat"].astype(np.float64) for v in VAL_VIDS])
    s_raw = np.linalg.svd(F, compute_uv=False)
    s_cen = np.linalg.svd(F - F.mean(0), compute_uv=False)
    rel = lambda s: s / s[0]
    energy = lambda s, k: float((s[:k] ** 2).sum() / (s ** 2).sum())
    return dict(n=int(len(F)), dim=int(F.shape[1]),
                raw_sv_rel_top12=[round(float(x), 6) for x in rel(s_raw)[:12]],
                centred_sv_rel_top12=[round(float(x), 6) for x in rel(s_cen)[:12]],
                raw_energy_top8=energy(s_raw, 8), centred_energy_top7=energy(s_cen, 7),
                raw_rank_1e3=int((rel(s_raw) > 1e-3).sum()), centred_rank_1e3=int((rel(s_cen) > 1e-3).sum()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True); ap.add_argument("--nms-cache", required=True)
    a = ap.parse_args()
    assert mp.get_start_method() == "fork", "variant classes reach the workers only through fork"
    root = paths.track_exp(a.exp); vdir = root / "variants"; vdir.mkdir(parents=True, exist_ok=True)
    bp, caches, _ = base("step17")
    sel = json.load(open(paths.track_exp("TRK16_stitch-operator-grasper") / "selection.json"))
    params = {**bp, **sel["winner_params"], **RI}
    trk20 = json.load(open(paths.track_exp("TRK20_hbgm-fixes_valcheck") / "summary.json"))["runs"]
    expect = {"NEW": trk20["NEW"]["mean_HOTA"], "NEW_minus_B": trk20["NEW_minus_B"]["mean_HOTA"]}

    spec = feature_spectrum(caches["val"])
    print("finding 1, DIR02 val features:", json.dumps(spec), flush=True)

    src = (Path(__file__).resolve().parent / "hbgm.py").read_text()
    bases = {"NEW": hbgm.HBGM, "NEW_minus_B": build(src, "AC", vdir)}
    nms_caches = {**caches, "val": a.nms_cache}
    res = {}
    for bname, H in bases.items():
        run_hbgm.HBGM = H
        jobs = [(v, extra, caches) for v, extra in VARIANTS] + [("nms0.3", {}, nms_caches)]
        for vname, extra, c in jobs:
            name = f"{bname}__{vname}"
            s, _ = run_config("val", name, {**params, **extra}, root=root, quiet=True, caches=c)
            res[name] = s
            print(f"{name:32s} val mean {s['mean_HOTA']:.4f} (" + "/".join(f"{s[q]['HOTA']:.2f}" for q in PERSP) +
                  f")  DetA {s['intraoperative']['DetA']:.2f}  AssA " + "/".join(f"{s[q]['AssA']:.1f}" for q in PERSP) +
                  "  #IDs " + "/".join(str(s['n_ids'][q]) for q in PERSP) + f"  #dets {s['n_dets']}", flush=True)
    gates = {b: dict(expected=expect[b], got=res[f"{b}__off"]["mean_HOTA"], ok=abs(res[f"{b}__off"]["mean_HOTA"] - expect[b]) < 1e-9)
             for b in bases}
    deltas = {v: {b: res[f"{b}__{v}"]["mean_HOTA"] - res[f"{b}__off"]["mean_HOTA"] for b in bases}
              for v in [n for n, _ in VARIANTS[1:]] + ["nms0.3"]}
    rec = {v: all(d > 0 for d in ds.values()) for v, ds in deltas.items()}
    detail = {n: dict(mean_HOTA=s["mean_HOTA"], n_ids=s["n_ids"], n_dets=s["n_dets"], caches=s["caches"],
                      **{q: {k: s[q][k] for k in ("HOTA", "DetA", "AssA", "LocA", "IDF1", "IDSW")} for q in PERSP})
              for n, s in res.items()}
    out = dict(rule="RESEARCH_LOG step 23 (pre-registered): recommended iff val mean HOTA rises on both bases; report only, val only",
               params=params, finding1_feature_spectrum=spec, gates=gates, delta_vs_off=deltas, recommended=rec, runs=detail,
               test="not run (step 23 is val only)")
    json.dump(out, open(root / "summary.json", "w"), indent=1)
    print("gates:", json.dumps(gates)); print("delta vs off:", json.dumps(deltas, indent=1)); print("recommended:", json.dumps(rec))


if __name__ == "__main__":
    main()
