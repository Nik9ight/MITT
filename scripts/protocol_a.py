"""Protocol A only (RESEARCH_LOG §2.9): pick the val-best config of a val grid, then score it ONCE on test.
Ties -> first config in grid order. Writes <exp>/results/protocol_A.json.
Usage: python protocol_a.py --exp TRKnn_... [--bank] [--test-dets ...] [--test-dirfeat ...] [--val-cache ...]
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from grid_hbgm import configs  # noqa: E402
from run_hbgm import PERSP, add_cache_args, caches_from, run_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True); ap.add_argument("--bank", action="store_true")
    ap.add_argument("--val-from", default=None, help="experiment holding the val grid results (default: --exp)")
    add_cache_args(ap)
    a = ap.parse_args()
    root = paths.track_exp(a.exp)
    vroot = paths.track_exp(a.val_from or a.exp)
    names = [n for n, _ in configs()]
    val = {n: json.load(open(vroot / "results" / "val" / f"{n}.json")) for n in names}
    A = max(names, key=lambda n: (val[n]["mean_HOTA"], -names.index(n)))
    params = dict(configs())[A]
    if a.bank:
        from kb import intraop_capacity
        params["iop_bank"] = intraop_capacity()
    s, _ = run_config("test", A, params, root=root, caches=caches_from(a))
    out = dict(A=A, val_mean_HOTA=val[A]["mean_HOTA"], test=s)
    out["val_from"] = str(vroot.relative_to(paths.TRACK))
    json.dump(out, open(root / "results" / "protocol_A.json", "w"), indent=1)
    print(f"A = {A} (val mean HOTA {val[A]['mean_HOTA']:.2f})")
    print("test HOTA " + " / ".join(f"{s[p]['HOTA']:.1f}" for p in PERSP) + f"  (mean {s['mean_HOTA']:.2f}); #IDs {s['n_ids']}")


if __name__ == "__main__":
    main()
