"""EXPERIMENT_PLAN v2 Phase B: evaluation and pre-registered decisions (RESEARCH_LOG step 30). VAL ONLY, never test.

Called by the segment scripts experiments/track/TRK27_planB_valsel/run_step30_seg{1,2,3}.sh. All state lives in
TRK27_planB_valsel/: eval/<tag>*.json (measurements), decisions/<id>.json (rule outcomes), decisions/stack.json (the current
accepted stack: detector, direction estimator, val cache, tracker params, DIR recipe), grid_<tag>/ (486-config grids).

  eval     --tag T --val-cache C [--grid]            tracking at the stack's params (+ subsets); detector subset AP; the
                                                      486-config base grid and its maximum (+ subsets)
  lambda                                              B2: pick lambda from the two seed-0 runs
  decide   --id B2|B3|B1a|B1b|B1c|B1d|B1e             apply the rule; update stack.json when accepted
  get      --key det|dir|val_cache|supcon|b1e_kinds   print a stack / decision value (for the shell)
  init                                                stack.json = SA = S0 (TRK22), once
Rules (fixed before any Phase B result; plan v2 §4 / §10):
  parent = the stack at the time of the decision; its "own-params" and "grid-max" numbers are the same (S0: 67.0103, TRK23 C0)
  B2  (3 seeds, chosen lambda): seed means, at the parent's params AND at each seed's grid max, both must pass §4 with target
      intracorp AssA >= +0.5. Accepted -> stack.dir = the seed-0 run, stack.params = its grid-max config, recipe supcon = lambda.
  B3  (3 seeds): as B2 with target mHOTA >= +0.5, plus seed-mean val grasper operator mAP not below the parent estimator's.
  Detector metrics (amended 2026-11-23, user decision, before any B1c / B1d / B1e result; step 30 "screen-metric amendment"):
  SUBSET criteria (smoke, clean) use class-agnostic AP50, because class-wise mAP50 on a subset swings by 10-17 points on
  classes with 1-7 GT boxes there; the OVERALL criterion keeps class-wise mAP50 (>= 55 boxes per class over all val).
  B1a (1 seed) passes the screen if val smoke-subset AP50 (agnostic) >= +0.5 and clean AP50 (agnostic) >= -1.0 vs the parent.
  B1b-d (1 seed) pass if val mAP50 (all, class-wise) >= -0.5 and clean AP50 (agnostic) >= -1.0 ("no harm": their own
      subsets have 1 / 8 / 32 frames).
  B1e (3 seeds; passing kinds + YD5 balanced sampling): seed means at each seed's grid max; target aHOTA (visual subset mHOTA)
      >= +0.5; §4 guards; clean AP50 (agnostic) seed mean >= -1.0. Accepted -> stack.det / val_cache / params from seed 0.
  (B1a / B1b were decided by segment 1 under the original class-wise rule; `screen_check` re-applies the amended rule to them,
  and the verdicts are the same.)
  NEUTRAL: 0 < gain < bar and no guard violated (not stacked). Otherwise REJECT.
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

EXP = "TRK27_planB_valsel"
ROOT = Path(os.environ.get("PLANB_ROOT", paths.track_exp(EXP)))  # override only for dry runs
EVAL, DEC = ROOT / "eval", ROOT / "decisions"
STACK = DEC / "stack.json"
REGISTRY = Path(os.environ.get("PLANB_REGISTRY", paths.EXP / "plan_registry.jsonl"))
P3 = ["intraoperative", "intracorporeal", "visibility"]
GRID_KEYS = {"w_dir", "match_thresh", "rec_thresh", "same_dir", "new_thresh", "interp_sec"}
SUBSETS = ["clean", "visual", "any_adverse", "smoke", "crowded", "occlusion"]
PY = sys.executable


def jload(p):
    return json.load(open(p))


def jdump(obj, p):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(p, "w"), indent=1)


def stack():
    return jload(STACK)


def init():
    if STACK.exists():
        print("stack exists:", stack()["name"]); return
    sel = jload(paths.TRACK / "TRK22_lost-sec_valsel" / "selection.json")
    t23 = jload(paths.TRACK / "TRK23_dir-image-attn_valsel" / "selection.json")["table"]["C0"]
    assert abs(t23["score"] - sel["winner_val"]) < 1e-9, "S0's grid maximum must be the S0 config (TRK23 C0)"
    jdump(dict(name="SA", det="DET07_yolo11l-640_remap", dir="DIR02_fsl_pad050_letterbox_wcbal",
               val_cache="CACHE18_val-dets-dirfeat_DET07-nms03-DIR02", params=sel["pipeline_params"], supcon=0.0,
               dir_grasper_mAP=86.9, eval_tag="S0", history=["SA = S0 (TRK22); Phase A: no component accepted"]), STACK)
    print("stack initialised: SA = S0")


def slim(full, subs):
    out = {p: {k: full[p][k] for k in ("HOTA", "DetA", "AssA", "LocA", "MOTA", "IDF1", "IDSW", "Frag")} for p in P3}
    out.update(mHOTA=full["mean_HOTA"], n_ids=full["n_ids"], params=full["params"], caches=full["caches"])
    out["subsets"] = {k: {"n_frames": v["n_frames"], "mHOTA": v["mHOTA"], **{f"{p}_HOTA": v[p]["HOTA"] for p in P3},
                          **{f"{p}_DetA": v[p]["DetA"] for p in P3}, **{f"{p}_AssA": v[p]["AssA"] for p in P3}}
                      for k, v in subs.items()}
    out["aHOTA"] = subs["visual"]["mHOTA"]
    return out


def track_eval(tag, val_cache, params):
    from run_hbgm import run_config, combine, VAL_VIDS
    import subset_eval as se
    full, per_seq = run_config("val", tag, params, root=ROOT / "tracks", quiet=True,
                               caches=dict(test_dets=None, test_dirfeat=None, val=val_cache))
    r = slim(full, se.evaluate(ROOT / "tracks", tag, SUBSETS))
    r["per_video_mHOTA"] = {v: combine(per_seq, [v])["mean_HOTA"] for v in VAL_VIDS}
    return r


def grid(tag, val_cache, params):
    """486-config base grid (grid_hbgm.py; resumable) with the stack's other params fixed; returns (best name, best params)."""
    from grid_hbgm import configs
    sub = str(ROOT / f"grid_{tag}")  # absolute: grid_hbgm resolves it as is
    fixed = [f"{k}={v}" for k, v in params.items() if k not in GRID_KEYS and k != "iop_bank" and v is not None]
    log = open(ROOT / f"grid_{tag}.log", "a")
    rc = subprocess.call([PY, str(paths.SCRIPTS / "grid_hbgm.py"), "--split", "val", "--exp", sub, "--bank", "--val-cache", val_cache,
                          "--fixed", *fixed], stdout=log, stderr=subprocess.STDOUT)
    assert rc == 0, f"grid {tag} failed (rc {rc}); see grid_{tag}.log"
    names = [n for n, _ in configs()]
    res = {n: jload(Path(sub) / "results" / "val" / f"{n}.json") for n in names}
    best = max(names, key=lambda n: (res[n]["mean_HOTA"], -names.index(n)))
    gp = dict(configs())[best]
    return best, {**params, **gp}


def cmd_eval(a):
    st = stack()
    out = {}
    out["own"] = track_eval(a.tag, a.val_cache, st["params"])
    import det_subset_ap
    out["det_ap"] = det_subset_ap.evaluate(a.val_cache)  # always (0.5 s): a later parent needs it for the B1 screens
    if a.grid:
        best, gp = grid(a.tag, a.val_cache, st["params"])
        out["grid_best"] = best
        out["gridmax"] = track_eval(f"{a.tag}_gridmax", a.val_cache, gp)
    out.update(tag=a.tag, val_cache=a.val_cache, stack_at_eval=st["name"])
    jdump(out, EVAL / f"{a.tag}.json")
    o = out["own"]
    print(f"{a.tag}: own-params mHOTA {o['mHOTA']:.3f} aHOTA {o['aHOTA']:.2f} intracorp AssA {o['intracorporeal']['AssA']:.2f}"
          + (f" | grid max {out['gridmax']['mHOTA']:.3f} ({out['grid_best']})" if a.grid else "")
          + f" | det mAP50 all {out['det_ap']['all']['mAP50']:.2f} smoke {out['det_ap']['smoke']['mAP50']:.2f}"
            f" clean {out['det_ap']['clean']['mAP50']:.2f}")


def parent_eval():
    """The parent's numbers: S0 at its own params (= its grid max), or the accepted candidate's grid-max evaluation."""
    st = stack()
    p = EVAL / f"{st['eval_tag']}.json"
    if not p.exists():
        assert st["eval_tag"] == "S0"
        import det_subset_ap
        jdump(dict(own=track_eval("S0", st["val_cache"], st["params"]), det_ap=det_subset_ap.evaluate(st["val_cache"]),
                   tag="S0", val_cache=st["val_cache"], stack_at_eval="SA"), p)
    e = jload(p)
    ref = e.get("gridmax", e["own"])
    assert abs(e["own"]["mHOTA"] - 67.01026326149493) < 1e-9 or st["eval_tag"] != "S0", "S0 gate failed"
    return e, ref


TARGET = dict(B2=lambda r: r["intracorporeal"]["AssA"], B3=lambda r: r["mHOTA"], B1e=lambda r: r["aHOTA"])


def mean_metrics(rs):
    keys = ["mHOTA", "aHOTA"]
    m = {k: float(np.mean([r[k] for r in rs])) for k in keys}
    for p in P3:
        m[p] = {k: float(np.mean([r[p][k] for r in rs])) for k in ("HOTA", "DetA", "AssA", "IDF1", "IDSW")}
    m["clean_mHOTA"] = float(np.mean([r["subsets"]["clean"]["mHOTA"] for r in rs]))
    return m


def rule(par, cand, tgt_name, tgt_par, tgt_cand, bar=0.5):
    viol = []
    if cand["mHOTA"] < par["mHOTA"] - 1e-9:
        viol.append(f"mHOTA {cand['mHOTA'] - par['mHOTA']:+.3f}")
    for p in P3:
        d = cand[p]["HOTA"] - par[p]["HOTA"]
        if d < -1.0:
            viol.append(f"{p} HOTA {d:+.2f}")
    dc = cand["clean_mHOTA"] - par["clean_mHOTA"]
    if dc < -1.0:
        viol.append(f"clean mHOTA {dc:+.2f}")
    g = tgt_cand - tgt_par
    dec = "accepted" if (g >= bar and not viol) else "neutral" if (0 < g < bar and not viol) else "rejected"
    return dict(decision=dec, gain=g, target=tgt_name, parent_target=tgt_par, cand_target=tgt_cand, guards=viol,
                d_mHOTA=cand["mHOTA"] - par["mHOTA"], d_clean=dc)


def as_par(r):
    m = {k: r[k] for k in ("mHOTA", "aHOTA")}
    for p in P3:
        m[p] = r[p]
    m["clean_mHOTA"] = r["subsets"]["clean"]["mHOTA"]
    return m


def registry(exp_id, tag, e, res, extra=None):
    with open(REGISTRY, "a") as f:
        f.write(json.dumps(dict(exp_id=exp_id, trk=EXP, tracker=tag, parent=stack()["name"], split="val", fps_setting=1,
                                online=True, metrics=dict(own=e.get("own"), gridmax=e.get("gridmax"), det_ap=e.get("det_ap")),
                                decision=res.get("decision"), reason=json.dumps({k: v for k, v in res.items() if k != "decision"}),
                                **(extra or {}))) + "\n")


def cmd_lambda(a):
    r = {lam: jload(EVAL / f"B2_l{lam}_s0.json")["own"]["intracorporeal"]["AssA"] for lam in ("0.1", "0.5")}
    lam = "0.5" if r["0.5"] > r["0.1"] else "0.1"  # ties -> 0.1
    jdump(dict(rule="higher val intracorp AssA at the stack's params, seed 0; ties -> 0.1", intracorp_AssA=r, chosen=float(lam)),
          DEC / "b2_lambda.json")
    print(lam)


def decide_trained(exp_id, tags, dir_runs=None, det_runs=None, caches=None):
    st = stack()
    pe, pref = parent_eval()
    es = [jload(EVAL / f"{t}.json") for t in tags]
    out = dict(id=exp_id, tags=tags, parent=st["name"])
    modes = ["gridmax"] if exp_id == "B1e" else ["own", "gridmax"]
    res = {}
    for mode in modes:
        cand = mean_metrics([e[mode] for e in es])
        par = as_par(pe["own"] if mode == "own" else pref)
        f = TARGET[exp_id]
        res[mode] = rule(par, cand, {"B2": "intracorp AssA", "B3": "mHOTA", "B1e": "aHOTA (visual)"}[exp_id], f(par), f(cand))
        res[mode]["seed_values"] = [f(e[mode]) for e in es]
    extra_viol = []
    if exp_id == "B3":
        maps = [jload(paths.DIR / d / "done.json")["best_val_grasper_mAP"] * 100 for d in dir_runs]
        out["grasper_mAP_seeds"] = maps
        if np.mean(maps) < st["dir_grasper_mAP"] - 1e-9:
            extra_viol.append(f"grasper mAP {np.mean(maps):.1f} < parent {st['dir_grasper_mAP']:.1f}")
    if exp_id == "B1e":
        dc = float(np.mean([e["det_ap"]["clean"]["AP50_agnostic"] for e in es])) - pe["det_ap"]["clean"]["AP50_agnostic"]
        out["clean_AP50_agnostic_delta"] = dc
        out["clean_mAP50_classwise_delta"] = (float(np.mean([e["det_ap"]["clean"]["mAP50"] for e in es]))
                                              - pe["det_ap"]["clean"]["mAP50"])  # report only
        if dc < -1.0:
            extra_viol.append(f"clean AP50 (agnostic) {dc:+.2f}")
    decs = [r["decision"] for r in res.values()]
    if extra_viol or "rejected" in decs:
        decision = "rejected"
    elif all(d == "accepted" for d in decs):
        decision = "accepted"
    else:
        decision = "neutral"
    out.update(modes=res, extra_guards=extra_viol, decision=decision)
    if decision == "accepted":
        e0 = es[0]
        new = dict(st)
        new.update(name=f"{st['name']}+{exp_id}", params=e0["gridmax"]["params"], val_cache=e0["val_cache"], eval_tag=tags[0],
                   history=st["history"] + [f"{exp_id} accepted: {tags[0]}"])
        if dir_runs:
            new["dir"] = dir_runs[0]
            new["dir_grasper_mAP"] = jload(paths.DIR / dir_runs[0] / "done.json")["best_val_grasper_mAP"] * 100
            if exp_id == "B2":
                new["supcon"] = jload(DEC / "b2_lambda.json")["chosen"]
            if exp_id == "B3":
                new["gfz"] = True
        if det_runs:
            new["det"] = det_runs[0]
        jdump(new, STACK)
    jdump(out, DEC / f"{exp_id}.json")
    for t, e in zip(tags, es):
        registry(exp_id, t, e, dict(decision=decision if t == tags[0] else "seed", **{m: {k: v for k, v in r.items()} for m, r in res.items()}))
    print(f"{exp_id}: {decision.upper()} | " + " | ".join(f"{m}: target {r['parent_target']:.3f} -> {r['cand_target']:.3f} "
                                                        f"({r['gain']:+.3f}), mHOTA {r['d_mHOTA']:+.3f}, guards {r['guards'] or 'ok'}"
                                                        for m, r in res.items()) + (f" | extra {extra_viol}" if extra_viol else ""))


def screen(exp_id, tag):
    """The amended screen rule (see the module docstring): subset criteria class-agnostic AP50, overall class-wise mAP50."""
    pe, _ = parent_eval()
    e = jload(EVAL / f"{tag}.json")
    p, c = pe["det_ap"], e["det_ap"]
    d_all = c["all"]["mAP50"] - p["all"]["mAP50"]
    d_clean, d_smoke = (c[k]["AP50_agnostic"] - p[k]["AP50_agnostic"] for k in ("clean", "smoke"))
    if exp_id == "B1a":
        ok = d_smoke >= 0.5 and d_clean >= -1.0
        why = f"smoke AP50 (agnostic) {d_smoke:+.2f} (>= +0.5), clean AP50 (agnostic) {d_clean:+.2f} (>= -1.0)"
    else:
        ok = d_all >= -0.5 and d_clean >= -1.0
        why = (f"all mAP50 (class-wise) {d_all:+.2f} (>= -0.5), clean AP50 (agnostic) {d_clean:+.2f} (>= -1.0); "
               "own subset not measurable on val")
    old = {k: c[k]["mAP50"] - p[k]["mAP50"] for k in ("all", "clean", "smoke")}  # the original class-wise deltas, report only
    res = dict(id=exp_id, tag=tag, rule="amended 2026-11-23: subset criteria class-agnostic AP50, overall class-wise mAP50",
               screen_pass=bool(ok), d_mAP50_all=d_all, d_AP50_agnostic_clean=d_clean, d_AP50_agnostic_smoke=d_smoke,
               classwise_deltas_report_only=old,
               subset_mAP50={k: c[k]["mAP50"] for k in c}, parent_subset_mAP50={k: p[k]["mAP50"] for k in p},
               subset_AP50_agnostic={k: c[k]["AP50_agnostic"] for k in c},
               parent_subset_AP50_agnostic={k: p[k]["AP50_agnostic"] for k in p},
               tracking_own_d_mHOTA=e["own"]["mHOTA"] - pe["own"]["mHOTA"], why=why,
               decision="screen-pass" if ok else "screen-fail")
    return e, res


def decide_screen(exp_id, tag):
    e, res = screen(exp_id, tag)
    jdump(res, DEC / f"{exp_id}.json")
    registry(exp_id, tag, e, res)
    print(f"{exp_id}: {'PASS' if res['screen_pass'] else 'FAIL'} — {res['why']}; tracking at stack params "
          f"Δ mHOTA {res['tracking_own_d_mHOTA']:+.3f}")


def cmd_screen_check(a):
    """Re-apply the amended rule to screens already decided under the original one (B1a, B1b); writes
    decisions/<id>_amended_check.json and never changes the recorded decision."""
    for i, t in zip(a.ids, a.tags):
        _, res = screen(i, t)
        orig = jload(DEC / f"{i}.json")
        res.update(original_verdict=orig["screen_pass"], same_verdict=orig["screen_pass"] == res["screen_pass"])
        jdump(res, DEC / f"{i}_amended_check.json")
        print(f"{i}: amended rule {'PASS' if res['screen_pass'] else 'FAIL'} — {res['why']} | original "
              f"{'PASS' if orig['screen_pass'] else 'FAIL'} | same verdict: {res['same_verdict']}")


def cmd_decide(a):
    i = a.id
    if i in ("B1a", "B1b", "B1c", "B1d"):
        decide_screen(i, a.tags[0])
    elif i in ("B2", "B3"):
        decide_trained(i, a.tags, dir_runs=a.runs)
    elif i == "B1e":
        decide_trained(i, a.tags, det_runs=a.runs)


def cmd_get(a):
    if a.key == "b1e_kinds":
        kinds = {"B1a": "smoke", "B1b": "specular", "B1c": "blur", "B1d": "fouling"}
        print(",".join(k for i, k in kinds.items() if jload(DEC / f"{i}.json")["screen_pass"]))
    else:
        v = stack()[a.key]
        print(v if not isinstance(v, bool) else str(v).lower())


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("init")
    e = sp.add_parser("eval"); e.add_argument("--tag", required=True); e.add_argument("--val-cache", required=True)
    e.add_argument("--grid", action="store_true")
    sp.add_parser("lambda")
    d = sp.add_parser("decide"); d.add_argument("--id", required=True); d.add_argument("--tags", nargs="+", required=True)
    d.add_argument("--runs", nargs="*", default=None)
    g = sp.add_parser("get"); g.add_argument("--key", required=True)
    sc = sp.add_parser("screen-check"); sc.add_argument("--ids", nargs="+", required=True); sc.add_argument("--tags", nargs="+", required=True)
    a = ap.parse_args()
    dict(init=lambda: init(), eval=lambda: cmd_eval(a), decide=lambda: cmd_decide(a), get=lambda: cmd_get(a),
         **{"lambda": lambda: cmd_lambda(a), "screen-check": lambda: cmd_screen_check(a)})[a.cmd]()


if __name__ == "__main__":
    main()
