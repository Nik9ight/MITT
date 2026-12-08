"""Pre-registered HBGM hyperparameter grid (RESEARCH_LOG §2.9). Resumable: configs with saved results are skipped.
Tracker text files are written under trackers_grid/ and deleted after evaluation; results/<split>/<cfg>.json/.pkl are kept.
Usage: python grid_hbgm.py --split val|test
       --fixed k=v ...  extra settings held fixed for every config (e.g. the TRK16 post-processing, step 18)
"""
import argparse, itertools, shutil, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from run_hbgm import PERSP, add_cache_args, caches_from, run_config  # noqa: E402

GRID = dict(w_dir=[0.25, 0.5, 0.75], match_thresh=[0.6, 0.8, 0.9], rec_thresh=[0.25, 0.5, 1.0],
            same_dir=[0.1, 0.25, 0.5], new_thresh=[0.5, 0.6, 0.7], interp_sec=[0.8, 5.0])
ROOT = paths.GRID_ROOT


def configs():
    keys = list(GRID)
    for vals in itertools.product(*(GRID[k] for k in keys)):
        p = dict(zip(keys, vals))
        yield "g_" + "_".join(f"{k}{v}" for k, v in p.items()), p


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--exp", default=ROOT.name, help="tracking experiment folder (results go to <exp>/results/)")
    ap.add_argument("--bank", action="store_true", help="add the intraop identity bank (capacity from training labels)")
    ap.add_argument("--fixed", nargs="*", default=[], help="k=v settings held fixed for every config (hbgm / stitch keys)")
    add_cache_args(ap)
    a = ap.parse_args()
    root = paths.track_exp(a.exp)
    fixed = {}
    if a.bank:
        from kb import intraop_capacity
        fixed["iop_bank"] = intraop_capacity()
        print("iop_bank capacity (training labels):", fixed["iop_bank"], flush=True)
    from hbgm import DEFAULTS
    from stitch import STITCH_DEFAULTS
    ALL = {**DEFAULTS, **STITCH_DEFAULTS}
    for kv in a.fixed:
        k, v = kv.split("=")
        fixed[k] = (v == "True") if isinstance(ALL[k], bool) else (None if v == "None" else float(v)) if ALL[k] is None else type(ALL[k])(v)
    if a.fixed:
        print("fixed for every config:", {k: v for k, v in fixed.items() if k != "iop_bank"}, flush=True)
    cfgs = list(configs()); t0 = time.time()
    for i, (name, p) in enumerate(cfgs, 1):
        if (root / "results" / a.split / f"{name}.json").exists():
            continue
        s, _ = run_config(a.split, name, {**p, **fixed}, root=root, quiet=True, caches=caches_from(a))
        for persp in PERSP:  # keep results, drop the bulky tracker text files
            shutil.rmtree(root / f"CholecTrack20-{persp}-{a.split}" / name, ignore_errors=True)
        print(f"[{i}/{len(cfgs)}] {name} mean HOTA {s['mean_HOTA']:.2f} "
              f"({s['intraoperative']['HOTA']:.1f}/{s['intracorporeal']['HOTA']:.1f}/{s['visibility']['HOTA']:.1f}) "
              f"elapsed {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
