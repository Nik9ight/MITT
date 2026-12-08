"""EXPERIMENT_PLAN v2 Phase A runner (RESEARCH_LOG step 27, pre-registered 2026-11-23). Val only, never test.

Greedy, sequential: A1 CMC -> A2 low-score association (tau sweep + operator veto) -> A3 confidence-gated embedding update ->
A5a GSI. Each experiment = parent stack + one component (a sweep of its parameters). Its parent is S0 (TRK22 pipeline_params)
plus every component accepted so far. Acceptance rule (plan v2 §4):
  sweep winner = best target among the configs that pass every guard (ties: earlier in the list = closer to S0);
  ACCEPT  target gain >= +0.5 (IDSW target: >= 5% fewer intraop IDSW), and the guards:
          mHOTA not lower, no perspective HOTA down > 1.0, clean-subset mHOTA down <= 1.0 (online components are causal by design);
  NEUTRAL 0 < gain < bar, no guard violated;  REJECT otherwise (or when no config passes the guards).
Also reported: per-val-video delta mHOTA, the effect on the online line S0_on (stitching + interpolation off), val x25 for online
winners, and the full subset table of the parent and the winner.

Outputs: experiments/track/TRK24_planA_assoc_valsel/{summary.json, CholecTrack20-*-val/<tracker>/, results/val/}
         experiments/plan_registry.jsonl (one line per config)
Usage:   python plan_phaseA.py [--only A1 A2 ...] [--exp TRKnn_...]
         step 28: python plan_phaseA.py --only A5b --exp TRK25_planA5b_linker_valsel   (parent = S0: A1-A5a were rejected)
"""
import argparse, json, subprocess, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from run_hbgm import VAL_VIDS, combine, run_config  # noqa: E402
import subset_eval as se  # noqa: E402

EXP = "TRK24_planA_assoc_valsel"
ROOT = paths.track_exp(EXP)
REGISTRY = paths.EXP / "plan_registry.jsonl"
S0_SEL = paths.TRACK / "TRK22_lost-sec_valsel" / "selection.json"
P = se.PERSP
ABBR = {"intraoperative": "iop", "intracorporeal": "icorp", "visibility": "vis"}
ONLINE_OFF = dict(st_gap=None, st_icorp=None, st_op=None, interp_sec=0.0)  # S0_on: no stitching, no interpolation

EXPERIMENTS = [
    dict(id="A1", component="cmc", online=True, target="assa_vis_intraop", subset=None, watch=["blur"],
         configs=[("A1_sparse_t0.3", {"cmc": "sparse_t0.3"}), ("A1_sparse_t0.5", {"cmc": "sparse_t0.5"}),
                  ("A1_ecc", {"cmc": "ecc"})]),
    dict(id="A2", component="lowscore_assoc", online=True, target="deta_smoke_refl_blur", subset="smoke_refl_blur",
         watch=["crowded"],
         configs=[(f"A2_th{th}_tl{tl}", {"t_high": th, "t_low": tl, "op_veto": 0.7}) for th in (0.5, 0.6) for tl in (0.1, 0.2, 0.3)]),
    dict(id="A3", component="gated_update", online=True, target="idsw_intraop", subset=None, watch=["crowded_occl"],
         configs=[(f"A3_af{af}_s{sg}", {"gate_alpha": af, "gate_sigma": sg}) for af in (0.9, 0.95) for sg in (0.4, 0.6)]),
    dict(id="A5a", component="gsi", online=False, target="assa_intracorp_intraop", subset=None, watch=[],
         configs=[(f"A5a_gsi{g}", {"gsi_gap": g}) for g in (0.4, 1.0, 2.0)]),
    # step 28 (pre-registered after step 27's result): learned appearance-free linker for intracorp gaps > 30 s (stitch.py S5)
    dict(id="A5b", component="longgap_linker", online=False, target="assa_intracorp_intraop", subset=None, watch=[],
         configs=[(f"A5b_link{t}", {"st_link": t}) for t in (0.5, 0.7, 0.9)]),
    # step 29: plan C2 memory gallery for recovery (parent SA = S0; Phase B waits for the GPU budget)
    dict(id="C2", component="memory_gallery", online=True, target="idsw_intraop", subset=None, watch=[],
         configs=[(f"C2_k{k}_{m}", {"gal_k": k, "gal_sim": m}) for k in (5, 10, 20) for m in ("max", "top3")]),
]


def target_value(name, full, subs):
    if name == "assa_vis_intraop":
        return float(np.mean([full["visibility"]["AssA"], full["intraoperative"]["AssA"]]))
    if name == "assa_intracorp_intraop":
        return float(np.mean([full["intracorporeal"]["AssA"], full["intraoperative"]["AssA"]]))
    if name == "deta_smoke_refl_blur":
        return float(np.mean([subs["smoke_refl_blur"][p]["DetA"] for p in P]))
    if name == "idsw_intraop":
        return float(full["intraoperative"]["IDSW"])
    raise ValueError(name)


def gain(name, parent, cand):
    """Improvement in the target's own unit: points, or the relative IDSW reduction (fraction) for IDSW targets."""
    if name.startswith("idsw"):
        return (parent - cand) / parent
    return cand - parent


BAR = lambda name: 0.05 if name.startswith("idsw") else 0.5


def git_hash():
    w = str(paths.WORK)
    h = subprocess.run(["git", "-C", w, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", w, "status", "--porcelain", "scripts"], capture_output=True, text=True).stdout.strip()
    return h + ("-dirty" if dirty else "")


def evaluate(name, params, subsets, repeat=1):
    full, per_seq = run_config("val", name, params, root=ROOT, quiet=True, repeat=repeat)
    subs = se.evaluate(ROOT, name, subsets) if subsets else {}
    per_vid = {v: combine(per_seq, [v])["mean_HOTA"] for v in VAL_VIDS}
    return dict(full=full, subs=subs, per_vid=per_vid)


def slim(r):
    f = r["full"]
    out = {p: {k: f[p][k] for k in ("HOTA", "DetA", "AssA", "LocA", "MOTA", "IDF1", "IDSW", "Frag")} for p in P}
    out.update(mHOTA=f["mean_HOTA"], n_ids=f["n_ids"])
    if "visual" in r["subs"]:
        out["aHOTA"] = r["subs"]["visual"]["mHOTA"]
    out["subsets"] = {k: {"n_frames": v["n_frames"], "mHOTA": v["mHOTA"],
                          **{f"{ABBR[p]}_{m}": v[p][m] for p in P for m in ("HOTA", "DetA", "AssA", "DetPr")}}
                      for k, v in r["subs"].items()}
    out["per_video_mHOTA"] = r["per_vid"]
    return out


def guards(par, cand):
    v = []
    if cand["full"]["mean_HOTA"] < par["full"]["mean_HOTA"] - 1e-9:
        v.append(f"mHOTA {cand['full']['mean_HOTA'] - par['full']['mean_HOTA']:+.2f}")
    for p in P:
        d = cand["full"][p]["HOTA"] - par["full"][p]["HOTA"]
        if d < -1.0:
            v.append(f"{p} HOTA {d:+.2f}")
    dc = cand["subs"]["clean"]["mHOTA"] - par["subs"]["clean"]["mHOTA"]
    if dc < -1.0:
        v.append(f"clean mHOTA {dc:+.2f}")
    return v


def run_experiment(ex, parent, parent_name, git, log):
    subsets = sorted({"clean", "visual", "any_adverse", *([ex["subset"]] if ex["subset"] else []), *ex["watch"]})
    tname = ex["target"]
    par = evaluate(f"{ex['id']}_parent", parent, subsets)
    par_t = target_value(tname, par["full"], par["subs"])
    rows = []
    for name, over in ex["configs"]:
        r = evaluate(name, {**parent, **over}, subsets)
        t = target_value(tname, r["full"], r["subs"])
        g = gain(tname, par_t, t)
        viol = guards(par, r)
        rows.append(dict(name=name, over=over, res=r, target=t, gain=g, viol=viol))
        log(f"  {name:18s} target {t:8.3f} (gain {g:+.4f})  mHOTA {r['full']['mean_HOTA']:.3f} "
            f"(Δ {r['full']['mean_HOTA'] - par['full']['mean_HOTA']:+.3f})  clean {r['subs']['clean']['mHOTA']:.2f}  "
            f"per-video Δ " + " ".join(f"{v} {r['per_vid'][v] - par['per_vid'][v]:+.2f}" for v in VAL_VIDS)
            + (f"  GUARD: {'; '.join(viol)}" if viol else ""))
    ok = [x for x in rows if not x["viol"]]
    pool = ok or rows
    best = max(pool, key=lambda x: x["gain"])  # max() keeps the first of equal gains = closest to S0
    bar = BAR(tname)
    if not ok:
        decision, why = "rejected", "no config passes the guards; best target " + best["name"]
    elif best["gain"] >= bar:
        decision, why = "accepted", ""
    elif best["gain"] > 0:
        decision, why = "neutral", f"gain below the bar {bar}"
    else:
        decision, why = "rejected", "no target gain"
    unit = "rel. IDSW reduction" if tname.startswith("idsw") else "points"
    reason = (f"target {tname} {par_t:.3f} -> {best['target']:.3f} ({best['gain']:+.4f} {unit}; bar {bar}); "
              f"mHOTA {best['res']['full']['mean_HOTA'] - par['full']['mean_HOTA']:+.3f}; "
              f"clean {best['res']['subs']['clean']['mHOTA'] - par['subs']['clean']['mHOTA']:+.2f}"
              + (f"; {why}" if why else "") + (f"; guards: {'; '.join(best['viol'])}" if best["viol"] else ""))
    log(f"  -> {ex['id']} {decision.upper()}: winner {best['name']}; {reason}")
    out = dict(id=ex["id"], component=ex["component"], online=ex["online"], target=tname, parent=parent_name,
               parent_params=parent, parent_target=par_t, parent_metrics=slim(par), decision=decision, reason=reason,
               winner=best["name"], winner_params=best["over"],
               configs=[dict(name=x["name"], params=x["over"], target=x["target"], gain=x["gain"], guards=x["viol"],
                             metrics=slim(x["res"])) for x in rows])
    # extra reporting for the winner: full subset table, online line, val x25
    allsub = se.subset_names()
    out["subset_table"] = {"parent": {k: v["mHOTA"] for k, v in se.evaluate(ROOT, f"{ex['id']}_parent", allsub).items()},
                           "winner": {k: v["mHOTA"] for k, v in se.evaluate(ROOT, best["name"], allsub).items()},
                           "n_frames": {k: int(sum(len(s) for s in se.subset_frames(k).values())) for k in allsub}}
    if ex["online"]:
        on_subs = ["clean"] + ([ex["subset"]] if ex["subset"] else [])
        on_par = evaluate(f"{ex['id']}_parent_on", {**parent, **ONLINE_OFF}, on_subs)
        on_win = evaluate(f"{best['name']}_on", {**parent, **best["over"], **ONLINE_OFF}, on_subs)
        on_par_t = target_value(tname, on_par["full"], on_par["subs"])
        on_win_t = target_value(tname, on_win["full"], on_win["subs"])
        out["online_line"] = dict(parent_mHOTA=on_par["full"]["mean_HOTA"], winner_mHOTA=on_win["full"]["mean_HOTA"],
                                  parent_target=on_par_t, winner_target=on_win_t)
        x25 = run_config("val", f"{best['name']}_x25", {**parent, **best["over"]}, root=ROOT, quiet=True, repeat=25)[0]
        out["val_x25_mHOTA"] = x25["mean_HOTA"]
        log(f"     online line: mHOTA {on_par['full']['mean_HOTA']:.3f} -> {on_win['full']['mean_HOTA']:.3f}, target "
            f"{on_par_t:.3f} -> {on_win_t:.3f};  winner val x25 mHOTA {x25['mean_HOTA']:.3f} "
            f"(1 fps {best['res']['full']['mean_HOTA']:.3f})")
    with open(REGISTRY, "a") as f:
        for x in rows:
            f.write(json.dumps(dict(exp_id=ex["id"], trk=EXP, tracker=x["name"], parent=parent_name, split="val", fps_setting=1,
                                    online=ex["online"], git=git, params=x["over"], metrics=slim(x["res"]),
                                    target=dict(name=tname, parent=par_t, value=x["target"], gain=x["gain"]),
                                    per_video_delta_mHOTA={v: x["res"]["per_vid"][v] - par["per_vid"][v] for v in VAL_VIDS},
                                    guards=x["viol"], sweep_winner=x["name"] == best["name"],
                                    decision=decision if x["name"] == best["name"] else "sweep",
                                    reason=reason if x["name"] == best["name"] else "")) + "\n")
    return out, (best["over"] if decision == "accepted" else None)


def main():
    global ROOT, EXP
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--exp", default=EXP, help="TRK folder for the outputs (A5b: TRK25_planA5b_linker_valsel)")
    a = ap.parse_args()
    EXP, ROOT = a.exp, paths.track_exp(a.exp)
    ROOT.mkdir(parents=True, exist_ok=True)
    sel = json.load(open(S0_SEL))
    parent, parent_name = dict(sel["pipeline_params"]), "S0"
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    git = git_hash()
    g = run_config("val", "S0_gate", parent, root=ROOT, quiet=True)[0]["mean_HOTA"]
    assert g == sel["winner_val"], f"S0 gate failed: {g} != {sel['winner_val']}"
    log(f"S0 gate: val mHOTA {g:.4f} == TRK22 winner_val (exact). git {git}")
    summary = dict(rule="plan v2 §4 / RESEARCH_LOG step 27", s0=sel["pipeline_params"], s0_val=g, git=git, experiments=[])
    for ex in EXPERIMENTS:
        if a.only and ex["id"] not in a.only:
            continue
        log(f"== {ex['id']} ({ex['component']}, target {ex['target']}), parent {parent_name}")
        out, acc = run_experiment(ex, parent, parent_name, git, log)
        summary["experiments"].append(out)
        if acc is not None:
            parent = {**parent, **acc}
            parent_name = f"{parent_name}+{ex['id']}"
    summary.update(final_stack=parent_name, final_params=parent)
    log(f"Phase A stack: {parent_name}")
    json.dump(summary, open(ROOT / "summary.json", "w"), indent=1)
    (ROOT / "phaseA.log").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
