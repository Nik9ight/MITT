"""Pre-registered val grids on a FIXED base pipeline (RESEARCH_LOG steps 16, 17); val selection, then test only on request.
  step16: class consensus (hbgm.py cls_pen) + offline tracklet stitching S1-S3 (stitch.py) on the TRK13 config  -> TRK15
  step17: S4 operator relabel of grasper identities (stitch.py st_op) on the TRK15 winner                      -> TRK16

  python grid_stitch.py --exp TRK15_hbgm-classcons-stitch --split val    # val grid (resumable); --grid step16 is the default
  python grid_stitch.py --exp TRK15_hbgm-classcons-stitch --final        # val selection only -> selection.json (no test)
  python grid_stitch.py --exp ... --score-test   # score the val winner ONCE on test: ONLY when the user asks for the final
                                                 # evaluation (§2.10 tightened protocol, 2026-11-03); refuses a second run
  python grid_stitch.py --grid step17 --exp TRK16_stitch-operator-grasper --split val | --final
Rule: max val mean HOTA, ties -> earlier config in grid order ("off" first in every factor, so config 1 = all off = the base).
Adopted only if it beats all-off. Outputs: <exp>/results/val/, <exp>/selection.json, <exp>/final_test/ (single test run).
(Until 2026-11-03, --final also scored test; TRK15 and TRK16 were run that way.)
"""
import argparse, itertools, json, shutil, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from grid_hbgm import configs as base_configs  # noqa: E402
from kb import intraop_capacity  # noqa: E402
from run_hbgm import PERSP, run_config  # noqa: E402

S1 = [dict(st_gap=None)] + [dict(st_gap=g, st_cls=c) for g in (1.0, 2.0, 3.0) for c in (True, False)]
GRIDS = dict(
    step16=dict(cls_pen=[dict(cls_pen=v) for v in (None, 0.1, 0.2, 0.3)], s1=S1, st_iop=[dict(st_iop=v) for v in (False, True)],
                st_icorp=[dict(st_icorp=v) for v in (None, 10.0, 30.0, 60.0)]),
    step17=dict(s4=[dict(st_op=None)] + [dict(st_op=m, st_op_unit=u) for m in (0.2, 0.5, 0.8) for u in ("vis", "icorp")]),
)
FACTORS = GRIDS["step16"]


def configs(factors=None):
    factors = factors or FACTORS
    for combo in itertools.product(*factors.values()):
        p = {k: v for d in combo for k, v in d.items()}
        yield "s_" + "_".join(f"{k}{v}" for k, v in p.items()), p


def base(grid="step16"):
    """The fixed base: step16 = TRK13's val-selected tracker config + bank (checked against TRK13's summary);
    step17 = that + the TRK15 val winner. Returns (params, caches, the base's val mean HOTA)."""
    s = json.load(open(paths.track_exp("TRK13_clean-reselection") / "summary.json"))
    p = dict(dict(base_configs())[s["final"]["A"]], iop_bank=intraop_capacity())
    # TRK13's own caches (historical; CACHE09/12/13 at NMS 0.7). Until step 24 these were asserted equal to the live defaults.
    c = dict(test_dets=s["test_caches"][0], test_dirfeat=s["test_caches"][1], val=s["table"]["DET07-DIR02"]["val_cache"])
    if grid == "step16":
        return p, c, s["final"]["val_mean_HOTA"]
    w = json.load(open(paths.track_exp("TRK15_hbgm-classcons-stitch") / "selection.json"))
    return {**p, **w["winner_params"]}, c, w["winner_val"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True)
    ap.add_argument("--split", choices=["val"])
    ap.add_argument("--final", action="store_true", help="val selection only -> selection.json; never touches test")
    ap.add_argument("--score-test", action="store_true",
                    help="score selection.json's val winner ONCE on test - only when the user asks for the final evaluation")
    ap.add_argument("--grid", choices=list(GRIDS), default="step16")
    a = ap.parse_args()
    root = paths.track_exp(a.exp)
    factors = GRIDS[a.grid]
    bp, caches, trk13_val = base(a.grid)
    cfgs = list(configs(factors))
    if a.split == "val":
        t0 = time.time()
        for i, (name, p) in enumerate(cfgs, 1):
            if (root / "results" / "val" / f"{name}.json").exists():
                continue
            s, _ = run_config("val", name, {**bp, **p}, root=root, quiet=True, caches=caches)
            for persp in PERSP:
                shutil.rmtree(root / f"CholecTrack20-{persp}-val" / name, ignore_errors=True)
            print(f"[{i}/{len(cfgs)}] {name} mean HOTA {s['mean_HOTA']:.2f} "
                  f"({s['intraoperative']['HOTA']:.1f}/{s['intracorporeal']['HOTA']:.1f}/{s['visibility']['HOTA']:.1f}) "
                  f"#IDs {s['n_ids']['intraoperative']}/{s['n_ids']['intracorporeal']}/{s['n_ids']['visibility']} "
                  f"elapsed {(time.time() - t0) / 60:.1f} min", flush=True)
            if i == 1:
                assert abs(s["mean_HOTA"] - trk13_val) < 1e-9, f"all-off {s['mean_HOTA']} != base val {trk13_val}"
                print(f"regression check: all-off reproduces the base's val {trk13_val:.4f}", flush=True)
        return
    if a.score_test:
        sel = json.load(open(root / "selection.json"))
        assert sel["winner"] != sel["all_off"], "all-off won on val: nothing to test"
        ft = root / "final_test"
        assert not (ft / "results" / "test").exists(), "test already scored once for this experiment; refusing a second run"
        s, _ = run_config("test", sel["winner"], {**bp, **sel["winner_params"]}, root=ft, caches=caches)
        sel["test"] = s
        json.dump(sel, open(root / "selection.json", "w"), indent=1)
        return
    assert a.final
    if (root / "selection.json").exists():
        assert not isinstance(json.load(open(root / "selection.json")).get("test"), dict), \
            "selection.json already holds this experiment's test result; refusing to overwrite it"
    names = [n for n, _ in cfgs]
    val = {n: json.load(open(root / "results" / "val" / f"{n}.json")) for n in names}  # all 224 must exist
    off = names[0]
    assert abs(val[off]["mean_HOTA"] - trk13_val) < 1e-9
    win = max(names, key=lambda n: (val[n]["mean_HOTA"], -names.index(n)))
    sel = dict(rule=f"RESEARCH_LOG {a.grid.replace('step', 'step ')}", base_params=bp, n_configs=len(names), all_off=off, all_off_val=val[off]["mean_HOTA"],
               winner=win, winner_val=val[win]["mean_HOTA"], winner_params=dict(cfgs)[win],
               winner_val_detail={p: val[win][p] for p in PERSP}, winner_val_ids=val[win]["n_ids"])
    abl = {}  # one-factor ablation (val): each factor's best value with the others off
    for f, opts in factors.items():
        cand = [n for n, p in cfgs if all(p[k] == v for g, o in factors.items() if g != f for k, v in o[0].items())]
        b = max(cand, key=lambda n: (val[n]["mean_HOTA"], -names.index(n)))
        abl[f] = dict(best=b, val_mean_HOTA=val[b]["mean_HOTA"], **{p: val[b][p]["HOTA"] for p in PERSP})
    sel["ablation_val"] = abl
    print(f"all-off (base) val {val[off]['mean_HOTA']:.2f}; winner {win} val {val[win]['mean_HOTA']:.2f}")
    for f, r in abl.items():
        print(f"  ablation {f:9s} best {r['best']}  val {r['val_mean_HOTA']:.2f}")
    sel["test"] = ("not run: all-off won on val, the base stays" if win == off
                   else "not run: val selection only; test needs --score-test, on the user's request")
    json.dump(sel, open(root / "selection.json", "w"), indent=1)
    print(sel["test"])


if __name__ == "__main__":
    main()
