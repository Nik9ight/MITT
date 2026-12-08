"""RESEARCH_LOG step 22: measure step 21's HBGM fixes (commit deab695) on val. Never touches test.

Fixes, reverted one by one from the current scripts/hbgm.py source (the repo file itself is never edited):
  A  _assign: max-cardinality then min-cost over edges < gate  (revert: old Hungarian, then drop pairs >= gate)
  B  Lost expiry also at the start of a frame                   (revert: only at the end of the frame)
  C  new vis/icorp IDs when a track's intraop parent changes    (revert: _set_slot only sets iop)
Variants are written to <exp>/variants/ for provenance and loaded as separate modules; run_hbgm's workers (fork) use them.

Runs (val, fixed config = TRK16 + step 20 RI): OLD (A, B, C reverted; gate: reproduces 66.82862570443979 exactly), NEW (as pulled),
report-only singles (OLD + one fix) and leave-one-out (NEW - one fix), NEW on val x25. Hierarchy violations are counted on the
tracker's own rows (history) and on the emitted rows (after stitching / interpolation, eval frames only).
  python verify_fixes.py --exp TRK20_hbgm-fixes_valcheck
"""
import argparse, importlib.util, json, multiprocessing as mp, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
import run_hbgm  # noqa: E402
from grid_stitch import base  # noqa: E402
from run_hbgm import PERSP, VAL_VIDS, load_seq, run_config  # noqa: E402
from stitch import STITCH_DEFAULTS  # noqa: E402

OLD_VAL = 66.82862570443979  # TRK16 val = TRK19 RI_1fps
RI = dict(kf_sec=1.0, ema_sec=True)
NEW_ASSIGN_START = "    def _assign(self, cost, thresh):\n"
OLD_ASSIGN = '''    def _assign(self, cost, thresh):
        if cost.size == 0:
            return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
        r, c = linear_sum_assignment(np.where(np.isfinite(cost), cost, 1e6))
        ok = [(i, j) for i, j in zip(r, c) if cost[i, j] < thresh]
        mi, mj = {i for i, _ in ok}, {j for _, j in ok}
        return ok, [i for i in range(cost.shape[0]) if i not in mi], [j for j in range(cost.shape[1]) if j not in mj]

'''
EXPIRE_START = "        self._expire_lost(t)  # expire before a match can reset the last-seen time\n"
SET_SLOT_NEW = '''        if tr.iop != sid and tr.iop != -1:
            tr.vis, tr.icorp = self._new("vis"), self._new("icorp")
        tr.iop = sid
'''
SET_SLOT_OLD = "        tr.iop = sid\n"


def revert(src, fix):
    if fix == "A":
        i = src.index(NEW_ASSIGN_START); j = src.index("    def _cls_gate(", i)
        assert src.count(NEW_ASSIGN_START) == 1
        return src[:i] + OLD_ASSIGN + src[j:]
    a, b = {"B": (EXPIRE_START, ""), "C": (SET_SLOT_NEW, SET_SLOT_OLD)}[fix]
    assert src.count(a) == 1, f"fix {fix}: source pattern not found exactly once"
    return src.replace(a, b)


def build(src, keep, out_dir):
    """Variant with only the fixes in `keep` (subset of 'ABC'); returns its HBGM class."""
    s = src
    for f in "ABC":
        if f not in keep:
            s = revert(s, f)
    name = "hbgm_fix_" + ("".join(keep) or "none")
    path = out_dir / f"{name}.py"
    path.write_text(s)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.HBGM


def violations(rows):
    """rows: iterable of (vis, icorp, iop). Lower-level IDs with more than one parent."""
    par = {k: defaultdict(set) for k in ("vis>icorp", "vis>iop", "icorp>iop")}
    for v, c, o in rows:
        par["vis>icorp"][v].add(c); par["vis>iop"][v].add(o); par["icorp>iop"][c].add(o)
    return {k: sum(len(s) > 1 for s in d.values()) for k, d in par.items()}


def history_rows(H, params, caches):
    out = []
    for vid in VAL_VIDS:
        s = load_seq("val", vid, caches)
        s["feat"] /= np.maximum(np.linalg.norm(s["feat"], axis=1, keepdims=True), 1e-9)
        order = np.argsort(s["frame"], kind="stable"); st = np.searchsorted(s["frame"][order], np.arange(s["n"] + 1))
        tr = H(s["fps"], **{k: v for k, v in params.items() if k not in STITCH_DEFAULTS})
        for t in range(s["n"]):
            i = order[st[t]:st[t + 1]]
            tr.step(t, s["xyxy"][i].astype(np.float64), s["conf"][i], s["cls"][i], s["feat"][i])
        out += [(vid, r[1], r[2], r[3]) for r in tr.history]
    return out


def emitted_rows(root, name):
    out = []
    for vid in VAL_VIDS:
        cols = {p: [ln.split(",")[1] for ln in (root / f"CholecTrack20-{p}-val" / name / "data" / f"{vid}.txt").read_text().splitlines()]
                for p in PERSP}
        out += [(vid, a, b, c) for a, b, c in zip(cols["visibility"], cols["intracorporeal"], cols["intraoperative"])]
    return out


def per_video(rows):
    tot = defaultdict(int)
    for vid in VAL_VIDS:
        for k, n in violations([r[1:] for r in rows if r[0] == vid]).items():
            tot[k] += n
    return dict(tot)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True)
    a = ap.parse_args()
    assert mp.get_start_method() == "fork", "variant classes reach the workers only through fork"
    root = paths.track_exp(a.exp); vdir = root / "variants"; vdir.mkdir(parents=True, exist_ok=True)
    src = (Path(__file__).resolve().parent / "hbgm.py").read_text()
    bp, caches, _ = base("step17")
    sel = json.load(open(paths.track_exp("TRK16_stitch-operator-grasper") / "selection.json"))
    params = {**bp, **sel["winner_params"], **RI}

    runs = [("OLD", "", 1), ("NEW", "ABC", 1), ("only_A", "A", 1), ("only_B", "B", 1), ("only_C", "C", 1),
            ("NEW_minus_A", "BC", 1), ("NEW_minus_B", "AC", 1), ("NEW_minus_C", "AB", 1), ("NEW_x25", "ABC", 25)]
    res, hier = {}, {}
    for name, keep, rep in runs:
        H = build(src, keep, vdir)
        run_hbgm.HBGM = H
        s, _ = run_config("val", name, params, root=root, quiet=True, caches=caches, repeat=rep)
        res[name] = s
        if rep == 1 and name in ("OLD", "NEW"):
            hier[name] = dict(tracker_rows=per_video(history_rows(H, params, caches)), emitted_rows=per_video(emitted_rows(root, name)))
        print(f"{name:12s} fixes {keep or '-':3s} x{rep:<2d} val mean {s['mean_HOTA']:.4f} (" +
              "/".join(f"{s[q]['HOTA']:.2f}" for q in PERSP) + ")  AssA " + "/".join(f"{s[q]['AssA']:.1f}" for q in PERSP) +
              f"  DetA {s['intraoperative']['DetA']:.2f}  #IDs " + "/".join(str(s['n_ids'][q]) for q in PERSP), flush=True)
    gate = abs(res["OLD"]["mean_HOTA"] - OLD_VAL) < 1e-9
    c2 = res["NEW_x25"]["mean_HOTA"] - res["NEW"]["mean_HOTA"]
    if not gate:
        decision = "GATE FAILED: OLD does not reproduce TRK16's val; variants invalid, nothing concluded"
    elif res["NEW"]["mean_HOTA"] >= res["OLD"]["mean_HOTA"]:
        decision = "NEW >= OLD on val: the pulled code is the pipeline's tracker"
    else:
        decision = "NEW < OLD on val: no automatic choice; results go to the user"
    detail = {n: dict(mean_HOTA=s["mean_HOTA"], tracker_fps=s["tracker_fps"], n_ids=s["n_ids"], n_dets=s["n_dets"],
                      **{q: {k: s[q][k] for k in ("HOTA", "DetA", "AssA", "LocA", "IDF1", "IDSW", "Frag")} for q in PERSP})
              for n, s in res.items()}
    out = dict(rule="RESEARCH_LOG step 22 (pre-registered); val only", source_commit="deab695", params=params, caches=caches,
               gate_OLD_reproduces=dict(expected=OLD_VAL, got=res["OLD"]["mean_HOTA"], ok=gate),
               C2_NEW_x25_minus_1fps=dict(diff=c2, tol=0.5, ok=abs(c2) <= 0.5), hierarchy_violations=hier,
               decision=decision, runs=detail, report_only=[n for n, _, _ in runs if n not in ("OLD", "NEW")],
               test="not run (step 22 is val only; test only on the user's explicit request for the final evaluation)")
    json.dump(out, open(root / "summary.json", "w"), indent=1)
    print(f"gate (OLD == {OLD_VAL:.4f}): {'PASS' if gate else 'FAIL'}; C2 NEW x25 - 1 fps {c2:+.4f}")
    print("hierarchy violations:", json.dumps(hier))
    print(decision)


if __name__ == "__main__":
    main()
