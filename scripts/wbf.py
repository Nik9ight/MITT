"""Weighted boxes fusion (Solovyev et al. 2021), standard settings, for detector ensembles (RESEARCH_LOG step 18).

Per class: boxes from all models sorted by confidence; each joins the first cluster whose fused box has IoU > iou_thr, else
starts a cluster. Fused box = confidence-weighted mean of its boxes; fused conf = mean conf × min(#boxes, #models) / #models
(so a box found by one model of four keeps a quarter of its confidence).
"""
import numpy as np

from hbgm import iou_matrix


def wbf(boxes, confs, classes, n_models, iou_thr=0.55):
    """boxes / confs / classes: lists (one entry per model) of (n, 4) xyxy, (n,), (n,) arrays for ONE frame.
    Returns fused (m, 4) boxes, (m,) confs, (m,) classes, sorted by confidence."""
    B = np.concatenate([np.asarray(b, np.float64).reshape(-1, 4) for b in boxes])
    S = np.concatenate([np.asarray(s, np.float64) for s in confs]); C = np.concatenate([np.asarray(c) for c in classes])
    out_b, out_s, out_c = [], [], []
    for c in np.unique(C):
        k = np.flatnonzero(C == c); k = k[np.argsort(-S[k], kind="stable")]
        members, fused = [], []
        for i in k:
            if fused:
                iou = iou_matrix(B[i][None], np.array(fused))[0]
                j = int(np.argmax(iou))
                if iou[j] > iou_thr:
                    members[j].append(i)
                    m = members[j]; fused[j] = (S[m][:, None] * B[m]).sum(0) / S[m].sum()
                    continue
            members.append([i]); fused.append(B[i].copy())
        for m, fb in zip(members, fused):
            out_b.append(fb); out_s.append(S[m].mean() * min(len(m), n_models) / n_models); out_c.append(c)
    if not out_b:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    o = np.argsort(-np.array(out_s), kind="stable")
    return np.array(out_b)[o], np.array(out_s)[o], np.array(out_c)[o]
