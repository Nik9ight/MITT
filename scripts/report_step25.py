"""RESEARCH_LOG step 25: after both val grids and select_candidates.py, check the gate, apply the pre-registered rule and add the
report-only numbers (val grasper operator mAP, feature spectra). Val only; never touches test.
  python report_step25.py --exp TRK23_dir-image-attn_valsel
Writes <exp>/summary.json.
"""
import argparse, csv, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from grid_hbgm import configs, GRID  # noqa: E402
from verify_findings import feature_spectrum  # noqa: E402

EST = {"C0": "DIR02_fsl_pad050_letterbox_wcbal", "C1": "DIR05_fsl_pad050_letterbox_wcbal_attnimg"}
CACHE = {"C0": "CACHE18_val-dets-dirfeat_DET07-nms03-DIR02", "C1": "CACHE21_val-dets-dirfeat_DET07-nms03-DIR05"}
SUB = {"C0": "val_DIR02", "C1": "val_DIR05"}


def best_map(est):
    rows = list(csv.DictReader(open(paths.DIR / est / "metrics.csv")))
    b = max(rows, key=lambda r: float(r["grasper_mAP"]))
    return dict(epochs=len(rows), best_epoch=int(b["epoch"]), grasper_mAP=float(b["grasper_mAP"]),
                **{k: float(b[k]) for k in ("AP_MSLH", "AP_ASRH", "AP_MSRH")})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True)
    a = ap.parse_args()
    root = paths.track_exp(a.exp)
    sel = json.load(open(root / "selection.json"))
    pipe = json.load(open(paths.PIPELINE / "selection.json"))
    pp = pipe["pipeline_params"]
    trk13 = next(n for n, p in configs() if all(p[k] == pp[k] for k in GRID))
    g = json.load(open(root / SUB["C0"] / "results" / "val" / f"{trk13}.json"))
    gate = dict(config=trk13, got=g["mean_HOTA"], expected=pipe["winner_val"], ok=abs(g["mean_HOTA"] - pipe["winner_val"]) < 1e-9)
    assert all(g["params"][k] == v for k, v in pp.items() if k != "iop_bank"), "grid fixed params differ from the pipeline's"
    win = sel["winner"]
    if not gate["ok"]:
        decision = "GATE FAILED: DIR02's grid does not reproduce the TRK22 pipeline; nothing concluded"
    elif win == "C1":
        decision = "DIR05 wins on val: pipeline = DIR05 + its best grid config (everything else fixed)"
    else:
        decision = "DIR02 wins (or ties) on val: pipeline stays TRK22"
    out = dict(rule="RESEARCH_LOG step 25 (pre-registered): max over the 486 base grid of val mean HOTA, pipeline fixed otherwise; "
                    "DIR05 only if strictly higher; val only",
               gate=gate, winner=win, winner_estimator=EST[win], decision=decision,
               scores={t: dict(estimator=EST[t], val_cache=CACHE[t], best_val=r["score"], best_config=r["config"],
                               **{q: r[q] for q in ("intraoperative", "intracorporeal", "visibility")}, n_ids=r["n_ids"])
                       for t, r in sel["table"].items()},
               new_pipeline_params=(dict(pp, **{k: sel["table"]["C1"]["params"][k] for k in GRID}) if (gate["ok"] and win == "C1") else None),
               report_only=dict(operator_mAP_val={t: best_map(EST[t]) for t in EST},
                                feature_spectrum_val={t: feature_spectrum(CACHE[t]) for t in CACHE}),
               test="not run (step 25 is val only; test once, only on the user's request for the final evaluation)")
    json.dump(out, open(root / "summary.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("gate", "winner_estimator", "decision", "scores")}, indent=1))
    for t in EST:
        m, f = out["report_only"]["operator_mAP_val"][t], out["report_only"]["feature_spectrum_val"][t]
        print(f"{EST[t]}: val grasper mAP {m['grasper_mAP'] * 100:.1f} (best epoch {m['best_epoch']} of {m['epochs']}); "
              f"centred singular values {f['centred_sv_rel_top12'][:6]}")


if __name__ == "__main__":
    main()
