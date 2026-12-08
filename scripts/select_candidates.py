"""Pick the best pipeline candidate on VAL (RESEARCH_LOG steps 14, 18). Score of a candidate = max over its grid's configs of
val mean HOTA. Ties -> the earlier listed candidate (list the incumbent first). Never touches test.
Usage: python select_candidates.py --exp TRK17_det-tta-wbf_valsel --cands C0=val_C0_DET07 C1=val_C1_DET07-tta ...
Writes <exp>/selection.json.
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from grid_hbgm import configs  # noqa: E402
from run_hbgm import PERSP  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True); ap.add_argument("--cands", nargs="+", required=True)
    a = ap.parse_args()
    root = paths.track_exp(a.exp)
    names = [n for n, _ in configs()]
    table = {}
    for c in a.cands:
        tag, sub = c.split("=")
        val = {n: json.load(open(root / sub / "results" / "val" / f"{n}.json")) for n in names}  # full grid must exist
        best = max(names, key=lambda n: (val[n]["mean_HOTA"], -names.index(n)))
        r = val[best]
        table[tag] = dict(grid=sub, score=r["mean_HOTA"], config=best, params=r["params"], caches=r["caches"], n_ids=r["n_ids"],
                          **{p: {k: r[p][k] for k in ("HOTA", "DetA", "AssA", "LocA", "IDF1")} for p in PERSP})
    tags = [c.split("=")[0] for c in a.cands]
    win = max(tags, key=lambda t: (table[t]["score"], -tags.index(t)))
    json.dump(dict(rule="max over the grid of val mean HOTA; ties -> earlier candidate; val only", table=table, winner=win,
                   test="not run (val selection only; test only on the user's request for the final evaluation)"),
              open(root / "selection.json", "w"), indent=1)
    for t in tags:
        r = table[t]
        print(f"{t}: val {r['score']:.2f}  " + "/".join(f"{r[p]['HOTA']:.1f}" for p in PERSP) +
              f"  DetA {r['intraoperative']['DetA']:.1f}  AssA " + "/".join(f"{r[p]['AssA']:.1f}" for p in PERSP) +
              f"  #IDs {r['n_ids']}  {r['config']}" + ("   <- winner" if t == win else ""))


if __name__ == "__main__":
    main()
