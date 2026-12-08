"""Turn the HBGM grids into the four pre-registered protocol results (RESEARCH_LOG §2.9).

A (headline): argmax mean-HOTA on val (1 fps) -> that config on test.   B: hbgm.DEFAULTS on test.
C: leave-one-video-out on test (select on 7, score the 8th; held-out results combined as TrackEval does).
D: argmax on all of test (optimistic upper bound).   Ties -> first config in grid order.
"""
import json, pickle, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
import run_eval  # noqa: F401,E402  (puts TrackEval on sys.path)
import trackeval  # noqa: E402
from grid_hbgm import ROOT, configs  # noqa: E402
from hbgm import DEFAULTS  # noqa: E402
from run_hbgm import PERSP, TEST_VIDS  # noqa: E402

H = trackeval.metrics.HOTA()
M = ("HOTA", "DetA", "AssA", "LocA")


def comb(per_seq, vids):
    out = {}
    for p in PERSP:
        r = H.combine_sequences({v: per_seq[p][v] for v in vids})
        out[p] = {k: float(np.mean(r[k])) * 100 for k in M}
    out["mean_HOTA"] = float(np.mean([out[p]["HOTA"] for p in PERSP]))
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--exp", default=ROOT.name)
    G = paths.track_exp(ap.parse_args().exp)
    names = [n for n, _ in configs()]
    val = {n: json.load(open(G / "results" / "val" / f"{n}.json")) for n in names}
    test = {n: json.load(open(G / "results" / "test" / f"{n}.json")) for n in names}
    tps = {n: pickle.load(open(G / "results" / "test" / f"{n}.pkl", "rb")) for n in names}
    best = lambda score: max(names, key=lambda n: (score(n), -names.index(n)))

    A = best(lambda n: val[n]["mean_HOTA"])
    D = best(lambda n: test[n]["mean_HOTA"])
    B = next(n for n, p in configs() if all(p[k] == DEFAULTS[k] for k in p))
    folds, held = {}, {p: {} for p in PERSP}
    for v in TEST_VIDS:
        rest = [u for u in TEST_VIDS if u != v]
        c = best(lambda n: comb(tps[n], rest)["mean_HOTA"])
        folds[v] = c
        for p in PERSP:
            held[p][v] = tps[c][p][v]
    C = comb(held, TEST_VIDS)

    def row(label, res):
        return label, {p: {k: res[p][k] for k in M} for p in PERSP}, res["mean_HOTA"]

    rows = [row("A  val-tuned (headline)", comb(tps[A], TEST_VIDS)), row("B  defaults", comb(tps[B], TEST_VIDS)),
            row("C  leave-one-video-out", C), row("D  test-tuned (upper bound)", comb(tps[D], TEST_VIDS))]
    print(f"{'protocol':30s} {'intraop HOTA/DetA/AssA':>24s} {'intracorp':>18s} {'visibility':>18s}  mean")
    for label, r, m in rows:
        print(f"{label:30s} " + "  ".join(f"{r[p]['HOTA']:5.1f}/{r[p]['DetA']:4.1f}/{r[p]['AssA']:4.1f}" for p in PERSP) + f"  {m:5.2f}")
    print("paper SurgiTrack FSL           67.3/70.8/64.1  55.2/70.8/43.2  61.6/70.9/53.9  61.37")
    print(f"\nA config (val mean HOTA {val[A]['mean_HOTA']:.2f}): {A}\nB config: {B}\nD config: {D}")
    print("C fold configs:", json.dumps(folds, indent=1))
    print(f"#IDs (intraop/intracorp/vis) A {test[A]['n_ids']}  D {test[D]['n_ids']}  (GT 70/247/916)")
    json.dump(dict(A=A, B=B, D=D, C_folds=folds, results={l: dict(per=r, mean=m) for l, r, m in rows},
                   A_full=test[A], D_full=test[D]), open(G / "results" / "protocols.json", "w"), indent=1)


if __name__ == "__main__":
    main()
