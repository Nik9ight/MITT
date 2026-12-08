"""Data-free module audit: synthetic behavior checks, not a tracking benchmark.

Run: python scripts/validate_paper_modules.py --output PAPER_VALIDATION_RESULTS.json
Exit 1 means at least one behavioral contract failed; 2 means a check errored.
The attention check evaluates the algebra in direction_model.py with synthetic
keys/parameters; it does not load or evaluate a trained PyTorch model.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy

from crops import padded_crop
from hbgm import ACTIVE, HBGM, LOST, OOB, OOCV
from stitch import STITCH_DEFAULTS, stitch

ROOT = Path(__file__).resolve().parents[1]
BOX = [0.0, 0.0, 10.0, 10.0]
FAR = [100.0, 0.0, 110.0, 10.0]
E1, E2 = [1.0, 0.0], [0.0, 1.0]


def step(tracker, t, detections=()):
    """A detection is (xyxy, confidence, class, unit direction feature)."""
    tracker.step(
        t,
        np.array([d[0] for d in detections], dtype=float).reshape(-1, 4),
        np.array([d[1] for d in detections], dtype=float),
        np.array([d[2] for d in detections], dtype=int),
        np.array([d[3] for d in detections], dtype=float).reshape(-1, 2),
    )


def ids(track):
    return [int(track.vis), int(track.icorp), int(track.iop)]


def stable_identity():
    tr = HBGM(1)
    step(tr, 0, [(BOX, 0.9, 0, E1)])
    first = ids(tr.tracks[0])
    step(tr, 1, [(BOX, 0.9, 0, E1)])
    return ids(tr.tracks[0]) == first, {"before": first, "after": ids(tr.tracks[0])}


def brief_loss():
    tr = HBGM(1)
    step(tr, 0, [(BOX, 0.9, 0, E1)])
    first = ids(tr.tracks[0])
    for t in range(1, 4):
        step(tr, t)
    state = tr.tracks[0].state
    step(tr, 4, [(BOX, 0.9, 0, E1)])
    return state == LOST and ids(tr.tracks[0]) == first, {"gap_state": state, "before": first, "after": ids(tr.tracks[0])}


def oocv_recovery():
    tr = HBGM(1)
    step(tr, 0, [(BOX, 0.9, 0, E1)])
    first = ids(tr.tracks[0])
    for t in range(1, 7):
        step(tr, t)
    state = tr.tracks[0].state
    step(tr, 7, [(BOX, 0.9, 0, E1)])
    after = ids(tr.tracks[0])
    return state == OOCV and after[0] != first[0] and after[1:] == first[1:], {"gap_state": state, "before": first, "after": after}


def oob_recovery():
    tr = HBGM(1)
    step(tr, 0, [(BOX, 0.9, 0, E1)])
    original = tr.tracks[0]
    first = ids(original)
    step(tr, 1, [(BOX, 0.9, 1, E1)])
    state = original.state
    step(tr, 2, [(BOX, 0.9, 0, E1)])
    after = ids(original)
    return state == OOB and after[0] != first[0] and after[1] != first[1] and after[2] == first[2], {"gap_state": state, "before": first, "after": after}


def timeout_before_match(fps):
    tr = HBGM(fps)
    step(tr, 0, [(BOX, 0.9, 0, E1)])
    first = ids(tr.tracks[0])
    boundary = int(5 * fps)
    for t in range(1, boundary + 1):
        step(tr, t)
    step(tr, boundary + 1, [(BOX, 0.9, 0, E1)])
    after = ids(tr.tracks[0])
    return after[0] != first[0] and after[1:] == first[1:], {
        "fps": fps, "elapsed_seconds": (boundary + 1) / fps,
        "before": first, "after": after, "expected": "new visibility ID, same parent IDs",
    }


def feasible_assignment():
    costs = np.array([[0.0, 0.79], [0.79, 0.81]])
    matches, _, _ = HBGM(1)._assign(costs, 0.8)
    return len(matches) == 2, {
        "costs": costs.tolist(), "threshold": 0.8,
        "actual_pairs": [[int(i), int(j)] for i, j in matches],
        "feasible_pairs": [[0, 1], [1, 0]],
        "contract": "maximize valid matches, then minimize their cost",
    }


def lost_direction_recovery(bank):
    tr = HBGM(1, w_dir=0.25, match_thresh=0.8, rec_thresh=1.0, new_thresh=0.7,
              iop_bank=[3, 1, 1, 1, 1, 1, 1] if bank else None)
    step(tr, 0, [(BOX, 0.9, 0, E1)])
    first = ids(tr.tracks[0])
    step(tr, 1)
    direction = [0.4, float(np.sqrt(0.84))]  # cosine distance 0.6 < recovery threshold
    step(tr, 2, [(FAR, 0.9, 0, direction)])
    step(tr, 3, [(FAR, 0.9, 0, direction)])
    active = [ids(t) for t in tr.tracks if t.state == ACTIVE]
    return active == [first], {"bank": bank, "original_ids": first, "active_ids": active,
                               "cosine_distance": 0.6, "spatial_direction_cost": 0.825,
                               "expected": "recover the sole same-class Lost track within five seconds"}


def matched_exchange_evidence():
    tr = HBGM(1, w_dir=0.25, match_thresh=0.8, same_dir=0.1)
    step(tr, 0, [(BOX, 0.9, 0, E1), (FAR, 0.9, 1, E2)])
    original = tr.tracks[0]
    step(tr, 1, [(FAR, 0.9, 1, E1)])
    return original.state == OOB, {"old_tool_state": original.state, "expected": OOB,
                                    "evidence": "a matched different-class detection now has the old tool's direction"}


def bank_hierarchy():
    tr = HBGM(1, iop_bank=[3, 1, 1, 1, 1, 1, 1])
    step(tr, 0, [(BOX, 0.9, 1, E1), (FAR, 0.9, 1, E2)])
    step(tr, 1, [(FAR, 0.9, 1, E2), (BOX, 0.9, 2, E1)])
    h = tr.outputs(1)
    violations = []
    for child, parent, label in [(1, 2, "visibility->intracorporeal"), (2, 3, "intracorporeal->intraoperative")]:
        for key in np.unique(h[:, child]):
            parents = np.unique(h[h[:, child] == key, parent]).astype(int).tolist()
            if len(parents) > 1:
                violations.append({"relation": label, "child_id": int(key), "parent_ids": parents})
    # Check whether the selected post-processing would repair this non-grasper case.
    post = stitch(h, np.array([1, 1, 1]), np.array([E1, E2, E2]), 1,
                  {**STITCH_DEFAULTS, "st_gap": 3.0, "st_icorp": 30.0, "st_op": 0.2},
                  same_dir=0.1, cap=[3, 1, 1, 1, 1, 1, 1], op=np.full((3, 4), 0.25))
    return not violations, {"rows_t_vis_icorp_iop": h[:, :4].astype(int).tolist(),
                            "violations": violations,
                            "rows_after_selected_stitching": post[:, :4].astype(int).tolist()}


def crop_border():
    img = np.full((8, 8, 3), 9, np.uint8)
    crop = padded_crop(img, (0, 0, 0.5, 0.5), 0.5)
    ok = crop.shape == (8, 8, 3) and np.all(crop[:2] == 0) and np.all(crop[:, :2] == 0) and np.all(crop[2:, 2:] == 9)
    return bool(ok), {"shape": list(crop.shape), "expected": "8x8 crop with two zero-filled top/left rows/columns"}


def interpolation():
    tr = HBGM(1, interp_sec=2)
    tr.history = [(0, 1, 1, 1, 0, 0, 10, 10, 0.9), (2, 1, 1, 1, 2, 0, 12, 10, 0.8)]
    out = tr.outputs(1)
    middle = out[out[:, 0] == 1]
    ok = len(middle) == 1 and np.allclose(middle[0, 4:8], [1, 0, 11, 10])
    return bool(ok), {"inserted_rows": middle.tolist()}


def attention_geometry():
    # The same K/Q/V matrix structure as DirectionEstimator.forward; no model weights.
    rng = np.random.default_rng(0)
    keys = rng.normal(size=(32, 49, 256))
    q, v = rng.normal(size=(8, 256)), rng.normal(size=(8, 256))
    scores = keys @ q.T / np.sqrt(256)
    scores -= scores.max(axis=-1, keepdims=True)
    attn = np.exp(scores)
    attn /= attn.sum(axis=-1, keepdims=True)
    feat = (attn @ v).mean(axis=1)
    pooled = attn.mean(axis=1) @ v
    rank = int(np.linalg.matrix_rank(feat - feat.mean(axis=0), tol=1e-10))
    error = float(np.max(np.abs(feat - pooled)))
    return rank <= 7 and error < 1e-10, {
        "kind": "algebraic property, not a trained-model accuracy test",
        "feature_width": 256, "value_vectors": 8, "centered_rank": rank,
        "mean_pooling_identity_error": error,
        "implication": "raw descriptors lie in the affine hull of eight global value vectors",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    checks = [
        ("stable_identity", stable_identity), ("brief_loss_keeps_ids", brief_loss),
        ("oocv_recovery_resets_visibility", oocv_recovery), ("oob_recovery_resets_lower_ids", oob_recovery),
        ("timeout_before_match_1fps", lambda: timeout_before_match(1)),
        ("timeout_before_match_25fps", lambda: timeout_before_match(25)),
        ("threshold_feasible_assignment", feasible_assignment),
        ("lost_direction_recovery_without_bank", lambda: lost_direction_recovery(False)),
        ("lost_direction_recovery_with_bank", lambda: lost_direction_recovery(True)),
        ("matched_detection_exchange_check", matched_exchange_evidence),
        ("bank_migration_preserves_hierarchy", bank_hierarchy),
        ("crop_border_zero_padding", crop_border), ("linear_interpolation", interpolation),
        ("attention_affine_dimension", attention_geometry),
    ]
    results = []
    for name, check in checks:
        try:
            passed, evidence = check()
            item = dict(name=name, status="PASS" if passed else "FAIL", evidence=evidence)
        except Exception as exc:
            item = dict(name=name, status="ERROR", error=f"{type(exc).__name__}: {exc}")
        results.append(item)
        print(f"{item['status']:5s} {name}")
    sources = ["hbgm.py", "crops.py", "direction_model.py", "train_direction.py", "run_hbgm.py", "stitch.py"]
    summary = {status: sum(r["status"] == status for r in results) for status in ("PASS", "FAIL", "ERROR")}
    report = dict(scope="synthetic only; no dataset, caches, model weights, or TrackEval loaded",
                  environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
                  source_sha256={f"scripts/{name}": hashlib.sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() for name in sources},
                  summary=summary, checks=results)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))
    raise SystemExit(2 if summary["ERROR"] else 1 if summary["FAIL"] else 0)


if __name__ == "__main__":
    main()
